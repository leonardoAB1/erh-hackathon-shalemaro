"""Start every skill from a known pose.

A model is trained, or a classical skill planned, from one start pose:
the VLA rest pose for the learned picks, the neutral pose (gripper up,
jaws down) for the rest. ``StartPoseSkill`` wraps a skill: it first goes
to the skill's start pose with a ``TaughtPoseSkill``, then starts the
skill itself. Already there (within ``ARRIVE_TOL`` on every body joint),
it starts the skill at once.

The pre-move never moves the gripper, so a held block stays in the jaws.
It is skipped when the step continues from mid-motion: after a handover
(a takeover or a fallback) or with the block already grasped, the skill
starts from where the arm is.

To the supervisor the wrapper is the wrapped skill: same name, strategy
and device, so the learned-failure count and the takeover see the real
strategy. Monitors see ``active``, the skill that moves the arm now, so
the stall window starts again between the phases and learned-only
monitors leave the pre-move alone.
"""

import time
from collections.abc import Callable, Mapping
from typing import Any

from shalemaro.contracts import FailReason, Strategy
from shalemaro.policy.arm import ArmCommander
from shalemaro.policy.ik_skill import ARRIVE_TOL, PlanError, TaughtPoseSkill
from shalemaro.skills import (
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

PoseSource = Callable[[], Mapping[str, float] | None]
"""The pose's joints now, None when it cannot be used (not taught)."""


def body(pose: Mapping[str, float]) -> dict[str, float]:
    """The pose without the gripper."""
    return {k: float(v) for k, v in pose.items() if k != GRIPPER}


def near(
    joints: Mapping[str, float] | None,
    pose: Mapping[str, float],
    tol: float = ARRIVE_TOL,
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
    HMI is used at once."""

    def __init__(
        self,
        name: str,
        source: PoseSource,
        arm: ArmCommander,
        keep_gripper: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(name, {}, arm, clock=clock)
        self.source = source
        self.keep_gripper = keep_gripper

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
            pose_name, source, arm, keep_gripper=True, clock=clock
        )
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
        if self.needs_premove(ctx):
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
        if status.state is SkillState.FAILED:
            self._stage = IDLE
            detail = f"start pose {self.start_pose}: {status.detail}"
            return SkillStatus(status.state, status.reason, detail)
        self._stage = MAIN
        self.skill.start(self._ctx)
        return RUNNING

    def cancel(self) -> None:
        if self._stage == PREMOVE:
            self.premove.cancel()
        else:
            self.skill.cancel()
        self._stage = IDLE
