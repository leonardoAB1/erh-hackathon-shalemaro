"""Monitors for the supervisor: each one can fail the running skill.

They match ``supervisor.Monitor``: called every tick with the context,
the skill and the seconds since it started, they return a ``FailReason``
or None.
"""

from collections import deque
from collections.abc import Callable

import numpy as np

from shalemaro.contracts import FailReason
from shalemaro.policy.arm import ArmCommander
from shalemaro.skills import CycleContext, Skill
from shalemaro.supervisor import Monitor

DEFAULT_STALL_WINDOW_S = 3.0
DEFAULT_MIN_MOTION = 1.0
"""Robot units: less motion than this over the window is a stall."""
DEFAULT_POSE_TOL_M = 0.03
GRIPPER = "gripper.pos"


def stall_monitor(
    arm: ArmCommander,
    window_s: float = DEFAULT_STALL_WINDOW_S,
    min_motion: float = DEFAULT_MIN_MOTION,
) -> Monitor:
    """STALL when no body joint moved ``min_motion`` in ``window_s``.

    The window starts again with every new skill. Keep ``window_s``
    longer than any planned pause of a skill (gripper settling).
    """
    history: deque[tuple[float, np.ndarray]] = deque()
    state = {"skill": None, "last": -1.0}

    def monitor(
        ctx: CycleContext, skill: Skill, elapsed: float
    ) -> FailReason | None:
        if skill is not state["skill"] or elapsed < state["last"]:
            history.clear()
            state["skill"] = skill
        state["last"] = elapsed
        joints = arm.read_joints()
        if joints is None:
            return None
        body = np.array([v for k, v in sorted(joints.items()) if k != GRIPPER])
        history.append((elapsed, body))
        while history and history[0][0] < elapsed - window_s:
            history.popleft()
        if elapsed < window_s or len(history) < 2:
            return None
        stack = np.stack([b for _, b in history])
        motion = float(np.max(stack.max(axis=0) - stack.min(axis=0)))
        return FailReason.STALL if motion < min_motion else None

    return monitor


def pose_error_monitor(
    get_gripper_world_pose: Callable[[], np.ndarray | None],
    fk: Callable[[], np.ndarray | None],
    T_world_base: np.ndarray,
    tol: float = DEFAULT_POSE_TOL_M,
) -> Monitor:
    """POSE_ERROR when the gripper tag and FK disagree by more than ``tol``
    metres.

    ``get_gripper_world_pose`` gives the gripper frame's 4x4 pose in
    ``world`` from its AprilTag, or None when the tag is not seen (then
    nothing is checked). ``fk`` gives the gripper's 4x4 pose in ``base``
    from the measured joints.
    """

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
        return FailReason.POSE_ERROR if error > tol else None

    return monitor
