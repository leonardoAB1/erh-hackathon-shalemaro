"""A learned policy (ACT, or a VLA with a task prompt) run by Studio.

``ActPolicySkill`` loads the model into the Studio session if needed, starts
it with ``set_control`` and stops it with ``set_control null``, which holds
the arm where it is. A learned pick has no done signal of its own, so a
``PoseReached`` condition decides DONE: the arm stayed close to a taught pose
(``[poses.inspect]`` in station.toml) for a while.

It fails the attempt itself on:

- ``stall``: no joint moved more than ``stall_tolerance`` for ``stall_s``
- ``diverging``: the commanded action is more than ``diverge_limit`` from
  the measured joints for ``diverge_ticks`` observations in a row
- ``error``: Studio refused a command, reported an ``error``, a failed
  control or follower, or the socket closed

Joint values and tolerances are in the robot's own units, the ones Studio
reports (``shoulder_pan.pos`` and so on).
"""

import time
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from shalemaro.contracts import FailReason, Strategy
from shalemaro.policy.arm import JOINTS
from shalemaro.policy.studio import (
    DEFAULT_BACKEND,
    DEFAULT_DEVICE,
    MODEL_GRACE_S,
    MODEL_HZ,
    Pending,
    StudioSession,
    model_control,
)
from shalemaro.skills import (
    DONE,
    RUNNING,
    CycleContext,
    SkillStatus,
    failed,
)

POSE_TOLERANCE = 5.0
POSE_HOLD_S = 0.5
STALL_TOLERANCE = 1.0
STALL_S = 4.0
DIVERGE_LIMIT = 40.0
DIVERGE_TICKS = 10
STALE_S = 1.0
"""No observation for this long while running is an error."""
GRIPPER = "gripper.pos"
WATCHED_COMPONENTS = ("control", "environment", "environment/follower")
"""A ``failed`` status of these ends the attempt."""


# --- taught poses -----------------------------------------------------------


def _joint_key(name: str) -> str:
    return name if name.endswith(".pos") else f"{name}.pos"


def parse_pose(raw: Any) -> dict[str, float] | None:
    """A taught pose from station.toml, in any of the forms it may take:

    - ``{"shoulder_pan.pos" = 1.0, ...}`` or ``{shoulder_pan = 1.0, ...}``
    - ``{joints = {...}}`` with either of those
    - ``{joints = [six values]}`` or a bare list, in ``JOINTS`` order

    Returns None when it is none of these.
    """
    if isinstance(raw, dict) and "joints" in raw:
        raw = raw["joints"]
    if isinstance(raw, list | tuple):
        if len(raw) != len(JOINTS):
            return None
        try:
            return {n: float(v) for n, v in zip(JOINTS, raw, strict=True)}
        except (TypeError, ValueError):
            return None
    if not isinstance(raw, dict):
        return None
    pose = {}
    for name, value in raw.items():
        key = _joint_key(name)
        if key in JOINTS and isinstance(value, int | float):
            pose[key] = float(value)
    return pose or None


def load_pose(name: str, path: Path | None = None) -> dict[str, float] | None:
    """``[poses.<name>]`` from station.toml, or None if it is not there or
    still a ``placeholder``, as the IK fallback (#69) writes it::

        [poses.inspect]
        shoulder_pan = 0.0
        shoulder_lift = -30.0
        ...
        gripper = 0.0
    """
    if path is None:
        from shalemaro.config import DEFAULT_CONFIG

        path = DEFAULT_CONFIG
    try:
        with path.open("rb") as handle:
            data = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError):
        return None
    poses = data.get("poses")
    if not isinstance(poses, dict):
        return None
    pose = poses.get(name)
    if isinstance(pose, dict) and pose.get("placeholder", False):
        return None
    return parse_pose(pose)


# --- done conditions --------------------------------------------------------


def joint_distance(
    a: dict[str, float], b: dict[str, float], joints: tuple[str, ...]
) -> float:
    """Largest absolute difference over ``joints`` both have."""
    shared = [j for j in joints if j in a and j in b]
    if not shared:
        return float("inf")
    return max(abs(a[j] - b[j]) for j in shared)


@dataclass
class PoseReached:
    """Done once the joints stay within ``tolerance`` of ``pose`` for
    ``hold_s``. The gripper is left out by default: it holds a block."""

    pose: dict[str, float]
    tolerance: float = POSE_TOLERANCE
    hold_s: float = POSE_HOLD_S
    joints: tuple[str, ...] = tuple(j for j in JOINTS if j != GRIPPER)
    _since: float | None = None

    def reset(self) -> None:
        self._since = None

    def update(self, state: dict[str, float], now: float) -> bool:
        if joint_distance(state, self.pose, self.joints) > self.tolerance:
            self._since = None
            return False
        if self._since is None:
            self._since = now
        return now - self._since >= self.hold_s


DoneCondition = Callable[[dict[str, float], float], bool]
"""Called with the measured joints and the time; True when the step is
done. ``PoseReached.update`` is one."""


# --- monitors ---------------------------------------------------------------


@dataclass
class StallWatch:
    """Fails when no joint moved more than ``tolerance`` for ``window_s``."""

    tolerance: float = STALL_TOLERANCE
    window_s: float = STALL_S
    _reference: dict[str, float] | None = None
    _since: float = 0.0

    def reset(self, now: float) -> None:
        self._reference = None
        self._since = now

    def update(self, state: dict[str, float], now: float) -> bool:
        if self._reference is None:
            self._reference, self._since = dict(state), now
            return False
        if joint_distance(state, self._reference, JOINTS) > self.tolerance:
            self._reference, self._since = dict(state), now
            return False
        return now - self._since > self.window_s


@dataclass
class DivergeWatch:
    """Fails when the action stays more than ``limit`` from the measured
    joints for ``ticks`` observations in a row."""

    limit: float = DIVERGE_LIMIT
    ticks: int = DIVERGE_TICKS
    _count: int = 0

    def reset(self) -> None:
        self._count = 0

    def update(self, state: dict[str, float], action: dict[str, float]) -> bool:
        if joint_distance(state, action, JOINTS) > self.limit:
            self._count += 1
        else:
            self._count = 0
        return self._count >= self.ticks


# --- the skill --------------------------------------------------------------


@dataclass
class ActPolicySkill:
    """A Studio model as a skill: ACT, or a VLA with ``task`` as prompt.

    ``device`` is the device the model is loaded on (CPU, GPU, NPU). Load
    it with ``prepare`` while idle, before the run. ``start`` never loads:
    a load holds Studio's session for seconds and would delay every stop.
    If the session holds another model, the attempt fails with ``error``.
    """

    session: StudioSession
    model_id: str
    name: str = "act"
    task: str = ""
    device: str = DEFAULT_DEVICE
    done: PoseReached | DoneCondition | None = None
    backend: str = DEFAULT_BACKEND
    variant: str = "original"
    hz: float = MODEL_HZ
    execution: str = "sync"
    grace_s: float = MODEL_GRACE_S
    stall: StallWatch = field(default_factory=StallWatch)
    diverge: DivergeWatch = field(default_factory=DivergeWatch)
    stale_s: float = STALE_S
    hold_on_done: bool = True
    clock: Callable[[], float] = time.monotonic
    strategy: Strategy = Strategy.LEARNED
    _running: bool = False
    _started: float = 0.0
    _commands: list[Pending] = field(default_factory=list)
    _errors_seen: int = 0
    _last_observation: float | None = None
    _error: str = ""

    def loaded(self) -> bool:
        model = self.session.model()
        return (
            model is not None
            and str(model.get("model_id")) == str(self.model_id)
            and model.get("device") == self.device
            and model.get("backend") == self.backend
        )

    def prepare(self) -> Pending | None:
        """Load the model on ``device`` unless it already is. Only while
        idle: the session raises ``BusyError`` while the arm is driven."""
        if self.loaded():
            return None
        return self.session.load_model(
            self.model_id, self.backend, self.device, self.variant
        )

    def start(self, ctx: CycleContext) -> None:
        now = self.clock()
        self._started = now
        self._errors_seen = len(self.session.errors)
        self._last_observation = None
        self.stall.reset(now)
        self.diverge.reset()
        owner = getattr(self.done, "__self__", self.done)
        if isinstance(owner, PoseReached):
            owner.reset()
        self._commands = []
        self._running = True
        if not self.loaded():
            self._error = (
                f"model {self.model_id} is not loaded on {self.device}; "
                "prepare() it while idle"
            )
            return
        try:
            control = model_control(
                self.task, self.hz, self.execution, grace_s=self.grace_s
            )
            self._commands.append(self.session.set_control(control))
        except ConnectionError as error:
            self._commands = []
            self._error = str(error)
            return
        self._error = ""

    def poll(self) -> SkillStatus:
        if not self._running:
            return failed(FailReason.CANCELLED)
        reason = self._check_errors()
        if reason:
            return self._fail(FailReason.ERROR, reason)
        if any(not command.done for command in self._commands):
            return RUNNING  # loading or switching; the step timeout bounds it
        now = self.clock()
        observation = self.session.observation
        if observation is None or observation.state is None:
            return self._stale(now)
        state = observation.state
        if observation.received != self._last_observation:
            self._last_observation = observation.received
            if self._past_grace(now) and observation.action is not None:
                if self.diverge.update(state, observation.action):
                    return self._fail(FailReason.DIVERGING)
        if now - observation.received > self.stale_s:
            return self._fail(FailReason.ERROR, "no joint state from Studio")
        done = self.done
        if isinstance(done, PoseReached):
            done = done.update
        if done is not None and done(state, now):
            self._running = False
            if self.hold_on_done:
                self._hold()
            return DONE
        if self._past_grace(now) and self.stall.update(state, now):
            return self._fail(FailReason.STALL)
        return RUNNING

    def cancel(self) -> None:
        """Hold the arm where it is. Safe at any time."""
        was_running, self._running = self._running, False
        if was_running:
            self._hold()

    def _hold(self) -> None:
        try:
            self.session.hold()
        except ConnectionError:
            pass

    def _past_grace(self, now: float) -> bool:
        return now - self._started >= self.grace_s

    def _stale(self, now: float) -> SkillStatus:
        if now - self._started > self.grace_s + self.stale_s:
            return self._fail(FailReason.ERROR, "no joint state from Studio")
        return RUNNING

    def _check_errors(self) -> str:
        if self._error:
            return self._error
        for command in self._commands:
            if command.failed:
                return f"{command.command}: {command.error_text}"
        if self.session.closed_reason is not None:
            return f"Studio session closed: {self.session.closed_reason}"
        for error in self.session.errors[self._errors_seen :]:
            if error.error_code != "failed" or (
                error.component in WATCHED_COMPONENTS
            ):
                return f"{error.component}: {error.message}"
        return ""

    def _fail(self, reason: FailReason, detail: str = "") -> SkillStatus:
        self.cancel()
        return failed(reason, detail)
