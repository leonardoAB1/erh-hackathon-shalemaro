"""Start every skill from a known pose.

A model is trained, or a classical skill planned, from one start pose:
the VLA rest pose for the learned picks, the neutral pose (gripper up,
jaws down) for the rest. ``StartPoseSkill`` wraps a skill: it first goes
to the skill's start pose with a ``TaughtPoseSkill``, then starts the
skill itself. Already near it (within ``NEAR_TOL`` on every body joint,
gripper ignored), it starts the skill at once.

Best effort: the pose logic is never why a step fails. A pre-move that
fails, times out (``PREMOVE_TIMEOUT_S``) or has no pose to go to just
starts the skill, and says so in ``note``. No monitor watches the
pre-move (``unmonitored``), so the stall monitor cannot fail it.

The pre-move never moves the gripper, so a held block stays in the jaws.
It is skipped when the step continues from mid-motion: after a handover
(a takeover or a fallback) or with the block already grasped, the skill
starts from where the arm is.

To the supervisor the wrapper is the wrapped skill: same name, strategy
and device, so the learned-failure count and the takeover see the real
strategy. Monitors see ``active``, the skill that moves the arm now, so
the stall window starts again when the skill itself starts.
"""

import logging
import time
from collections.abc import Callable, Mapping
from typing import Any

from shalemaro.contracts import FailReason, Strategy
from shalemaro.policy.arm import ArmCommander
from shalemaro.policy.ik_skill import PlanError, TaughtPoseSkill
from shalemaro.skills import (
    DONE,
    GRASPED,
    HANDOVER,
    RUNNING,
    CycleContext,
    Skill,
    SkillState,
    SkillStatus,
    failed,
)

GRIPPER = "gripper.pos"
PREMOVE = "premove"
MAIN = "main"
IDLE = "idle"
NEAR_TOL = 10.0
"""Robot units: every body joint this close to the pose is there."""
PREMOVE_TIMEOUT_S = 6.0
"""A pre-move or a best-effort pose move gives up after this."""

log = logging.getLogger(__name__)

PoseSource = Callable[[], Mapping[str, float] | None]
"""The pose's joints now, None when it cannot be used (not taught)."""


def body(pose: Mapping[str, float]) -> dict[str, float]:
    """The pose without the gripper."""
    return {k: float(v) for k, v in pose.items() if k != GRIPPER}


def near(
    joints: Mapping[str, float] | None,
    pose: Mapping[str, float],
    tol: float = NEAR_TOL,
) -> bool:
    """Every body joint of ``pose`` within ``tol`` of ``joints``."""
    if not joints:
        return False
    return all(
        name in joints and abs(joints[name] - value) <= tol
        for name, value in body(pose).items()
    )


def continues(ctx: CycleContext) -> bool:
    """The step goes on from mid-motion: no pre-move."""
    return HANDOVER in ctx.extras or bool(ctx.extras.get(GRASPED))


class NamedPoseSkill(TaughtPoseSkill):
    """A taught pose read when the skill starts, so a pose saved from the
    HMI is used at once.

    ``best_effort`` (Home): when the move fails or takes longer than
    ``timeout_s``, it tries ``fallback`` once, then reports DONE anyway.
    Only a cancel fails it.
    """

    def __init__(
        self,
        name: str,
        source: PoseSource,
        arm: ArmCommander,
        keep_gripper: bool = False,
        clock: Callable[[], float] = time.monotonic,
        best_effort: bool = False,
        fallback: PoseSource | None = None,
        timeout_s: float = PREMOVE_TIMEOUT_S,
    ) -> None:
        super().__init__(name, {}, arm, clock=clock)
        self.source = source
        self.keep_gripper = keep_gripper
        self.best_effort = best_effort
        self.fallback = fallback
        self.timeout_s = timeout_s
        self.unmonitored = best_effort
        """No monitor fails a best-effort move."""
        self.note = ""
        self._clock = clock
        self._first = source
        self._began = 0.0

    def start(self, ctx: CycleContext) -> None:
        self.source = self._first
        self.note = ""
        self._ctx = ctx
        self._began = self._clock()
        super().start(ctx)

    def poll(self) -> SkillStatus:
        status = super().poll()
        if not self.best_effort:
            return status
        late = (
            status.state is SkillState.RUNNING
            and self._clock() - self._began > self.timeout_s
        )
        failed_move = status.state is SkillState.FAILED and (
            status.reason is not FailReason.CANCELLED
        )
        if not (late or failed_move):
            return status
        why = "timed out" if late else status.detail
        if self.fallback is not None and self.source is not self.fallback:
            self.note = f"{self.name}: {why}; trying the fallback pose"
            log.warning(self.note)
            super().cancel()
            self.source = self.fallback
            self._began = self._clock()
            super().start(self._ctx)
            return RUNNING
        self.note = f"{self.name}: {why}; carrying on"
        log.warning(self.note)
        if late:
            super().cancel()
        return DONE

    def plan(self, ctx: CycleContext, joints: dict[str, float]) -> list[Any]:
        pose = self.source()
        if not pose:
            raise PlanError(FailReason.ERROR, f"{self.name}: pose not taught")
        self.pose = body(pose) if self.keep_gripper else dict(pose)
        return super().plan(ctx, joints)


class StartPoseSkill:
    """``skill``, started from the pose ``source`` gives."""

    def __init__(
        self,
        skill: Skill,
        pose_name: str,
        source: PoseSource,
        arm: ArmCommander,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.skill = skill
        self.start_pose = pose_name
        self.source = source
        self.arm = arm
        self.premove = NamedPoseSkill(
            pose_name,
            source,
            arm,
            keep_gripper=True,
            clock=clock,
            best_effort=True,
        )
        self.note = ""
        """Why the last pre-move was skipped or given up, for the log."""
        self._stage = IDLE
        self._ctx: CycleContext | None = None

    @property
    def name(self) -> str:
        return self.skill.name

    @property
    def strategy(self) -> Strategy:
        return self.skill.strategy

    @property
    def device(self) -> str:
        return self.skill.device

    @property
    def active(self) -> Skill:
        """The skill that moves the arm now, for the monitors."""
        return self.premove if self._stage == PREMOVE else self.skill

    @property
    def unmonitored(self) -> bool:
        """No monitor fails the step during the pre-move."""
        return self._stage == PREMOVE

    @property
    def phase(self) -> str:
        if self._stage == PREMOVE:
            return f"to {self.start_pose}"
        return str(getattr(self.skill, "phase", "") or "")

    def __getattr__(self, attr: str) -> Any:
        # loaded, release, set_device, prepare: the wrapped skill's.
        if attr == "skill":
            raise AttributeError(attr)
        return getattr(self.skill, attr)

    def needs_premove(self, ctx: CycleContext) -> bool:
        if continues(ctx):
            return False
        pose = self.source()
        if not pose:
            return False
        return not near(self.arm.read_joints(), pose)

    def start(self, ctx: CycleContext) -> None:
        self._ctx = ctx
        self.note = ""
        try:
            premove = self.needs_premove(ctx)
        except Exception as error:  # noqa: BLE001 - best effort
            self.note = f"start pose {self.start_pose}: {error}"
            log.warning(self.note)
            premove = False
        if premove:
            self._stage = PREMOVE
            self.premove.start(ctx)
            return
        self._stage = MAIN
        self.skill.start(ctx)

    def poll(self) -> SkillStatus:
        if self._stage == MAIN:
            return self.skill.poll()
        if self._stage != PREMOVE or self._ctx is None:
            return failed(FailReason.CANCELLED)
        status = self.premove.poll()
        if status.state is SkillState.RUNNING:
            return RUNNING
        if status.reason is FailReason.CANCELLED:
            self._stage = IDLE
            return status
        # Done, or given up (best effort): the skill starts from here.
        self.note = self.premove.note
        self._stage = MAIN
        self.skill.start(self._ctx)
        return RUNNING

    def cancel(self) -> None:
        if self._stage == PREMOVE:
            self.premove.cancel()
        else:
            self.skill.cancel()
        self._stage = IDLE
