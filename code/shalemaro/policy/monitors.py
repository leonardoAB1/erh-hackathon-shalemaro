"""Monitors for the supervisor: each one can fail the running skill.

They match ``supervisor.Monitor``: called every tick with the context,
the skill and the seconds since it started, they return a ``FailReason``
or None. A failed learned skill hands the step to its fallback (IK) in the
same tick; wrap a monitor in ``only_learned`` so it never fails the
fallback itself.
"""

import time
from collections import deque
from collections.abc import Callable
from typing import Any

import numpy as np

from shalemaro.contracts import FailReason, Strategy
from shalemaro.policy.arm import ArmCommander
from shalemaro.policy.joints import ArmJoints
from shalemaro.skills import CycleContext, Skill
from shalemaro.supervisor import Monitor

DEFAULT_STALL_WINDOW_S = 3.0
DEFAULT_MIN_MOTION = 1.0
"""Robot units: less motion than this over the window is a stall."""
DEFAULT_POSE_TOL_M = 0.03
DEFAULT_POSE_CONSECUTIVE = 1
"""Checks in a row over the tolerance before POSE_ERROR."""
DEFAULT_LIMIT_MARGIN_RAD = 0.05
"""About 3 degrees: closer to a joint limit than this is too close."""
DEFAULT_TAG_PERIOD_S = 0.5
"""Look for the gripper tag at most this often: detection takes a few
milliseconds of the tick."""
GRIPPER = "gripper.pos"


def stall_monitor(
    arm: ArmCommander,
    window_s: float = DEFAULT_STALL_WINDOW_S,
    min_motion: float = DEFAULT_MIN_MOTION,
    learned_window_s: float | None = None,
) -> Monitor:
    """STALL when no body joint moved ``min_motion`` in ``window_s``.

    The window starts again with every new skill, and with every phase
    of a skill in phases (the supervisor passes its ``active``). Keep
    ``window_s`` longer than any planned pause of a skill (gripper
    settling).
    """
    history: deque[tuple[float, np.ndarray]] = deque()
    state: dict[str, Any] = {"skill": None, "last": -1.0, "since": 0.0}

    def monitor(
        ctx: CycleContext, skill: Skill, elapsed: float
    ) -> FailReason | None:
        if skill is not state["skill"] or elapsed < state["last"]:
            history.clear()
            state["skill"] = skill
            state["since"] = elapsed
        state["last"] = elapsed
        joints = arm.read_joints()
        if joints is None:
            return None
        body = np.array([v for k, v in sorted(joints.items()) if k != GRIPPER])
        history.append((elapsed, body))
        window = window_s
        if learned_window_s is not None and (
            skill.strategy is Strategy.LEARNED
        ):
            window = learned_window_s
        while history and history[0][0] < elapsed - window:
            history.popleft()
        if elapsed - state["since"] < window or len(history) < 2:
            return None
        stack = np.stack([b for _, b in history])
        motion = float(np.max(stack.max(axis=0) - stack.min(axis=0)))
        return FailReason.STALL if motion < min_motion else None

    return monitor


def only_learned(monitor: Monitor) -> Monitor:
    """``monitor``, run only while a learned skill drives the step."""

    def wrapped(
        ctx: CycleContext, skill: Skill, elapsed: float
    ) -> FailReason | None:
        if skill.strategy is not Strategy.LEARNED:
            return None
        return monitor(ctx, skill, elapsed)

    return wrapped


def joint_limit_monitor(
    arm: ArmCommander,
    joints: ArmJoints,
    lower: np.ndarray,
    upper: np.ndarray,
    margin_rad: float = DEFAULT_LIMIT_MARGIN_RAD,
) -> Monitor:
    """JOINT_LIMIT when a body joint comes within ``margin_rad`` of its
    limit (``lower``, ``upper``: radians in ``ARM_JOINTS`` order, as in
    ``Kinematics``).

    Only a joint that entered the band while this skill ran counts: a
    start pose that already sits near a limit does not fail every skill.
    """
    state: dict[str, Any] = {"skill": None, "last": -1.0, "near": None}

    def monitor(
        ctx: CycleContext, skill: Skill, elapsed: float
    ) -> FailReason | None:
        reading = arm.read_joints()
        if reading is None:
            return None
        q = joints.to_radians(reading)
        near = (q < lower + margin_rad) | (q > upper - margin_rad)
        if skill is not state["skill"] or elapsed < state["last"]:
            state["skill"] = skill
            state["near"] = near
        state["last"] = elapsed
        entered = near & ~state["near"]
        return FailReason.JOINT_LIMIT if bool(entered.any()) else None

    return monitor


def gripper_tag_pose(
    latest: Callable[[], np.ndarray | None],
    detect: Callable[[np.ndarray], dict[int, np.ndarray]],
    tag: int,
    T_world_cam: Callable[[], np.ndarray | None],
    period_s: float = DEFAULT_TAG_PERIOD_S,
    clock: Callable[[], float] = time.monotonic,
) -> Callable[[], np.ndarray | None]:
    """The gripper tag's 4x4 pose in ``world`` from the overhead camera,
    at most every ``period_s``; None between looks, without a frame or a
    camera pose, or when the tag is not seen.

    ``detect`` gives ``T_cam_tag`` by tag id for one frame.
    """
    last = {"at": -period_s}

    def pose() -> np.ndarray | None:
        now = clock()
        if now - last["at"] < period_s:
            return None
        last["at"] = now
        frame = latest()
        camera = T_world_cam()
        if frame is None or camera is None:
            return None
        found = detect(frame).get(tag)
        return None if found is None else camera @ found

    return pose


def pose_error_monitor(
    get_gripper_world_pose: Callable[[], np.ndarray | None],
    fk: Callable[[], np.ndarray | None],
    T_world_base: np.ndarray,
    tol: float = DEFAULT_POSE_TOL_M,
    consecutive: int = DEFAULT_POSE_CONSECUTIVE,
) -> Monitor:
    """POSE_ERROR when the gripper tag and FK disagree by more than ``tol``
    metres, ``consecutive`` checks in a row.

    ``get_gripper_world_pose`` gives the gripper frame's 4x4 pose in
    ``world`` from its AprilTag, or None when the tag is not seen (then
    nothing is checked). ``fk`` gives the gripper's 4x4 pose in ``base``
    from the measured joints.
    """
    over = {"count": 0}

    def monitor(
        ctx: CycleContext, skill: Skill, elapsed: float
    ) -> FailReason | None:
        seen = get_gripper_world_pose()
        if seen is None:
            return None
        pose = fk()
        if pose is None:
            return None
        expected = T_world_base @ pose
        error = float(np.linalg.norm(expected[:3, 3] - seen[:3, 3]))
        over["count"] = over["count"] + 1 if error > tol else 0
        if over["count"] >= consecutive:
            over["count"] = 0
            return FailReason.POSE_ERROR
        return None

    return monitor
