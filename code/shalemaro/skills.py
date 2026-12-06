"""Skills: anything that moves the arm for one step of the cycle.

The orchestrator never talks to a model or the arm directly. It starts a
skill, polls it every tick and cancels it on pause, stop or emergency stop.
A learned policy, an IK motion and a taught pose all look the same here.
"""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol

from shalemaro.contracts import Block, FailReason, Pose, Station, Strategy
from shalemaro.fsm import Step


class SkillState(StrEnum):
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


@dataclass(frozen=True)
class SkillStatus:
    state: SkillState
    reason: FailReason | None = None
    detail: str = ""


RUNNING = SkillStatus(SkillState.RUNNING)
DONE = SkillStatus(SkillState.DONE)


def failed(reason: FailReason, detail: str = "") -> SkillStatus:
    return SkillStatus(SkillState.FAILED, reason, detail)


HANDOVER = "handover"
"""``CycleContext.extras`` key: a ``Handover`` from the skill before."""
GRASPED = "grasped"
"""``CycleContext.extras`` key: True when the jaws held the block at the
handover."""


@dataclass(frozen=True)
class Handover:
    """What a cancelled skill leaves to the one that takes over."""

    skill: str
    status: SkillStatus
    progress: str = ""
    """Its phase when it stopped, if it reports one."""
    grasped: bool | None = None
    """Whether the jaws held the block, None when not known."""


@dataclass
class CycleContext:
    """What a skill needs to know about the step it runs."""

    step: Step
    block: Block | None = None
    station: Station | None = None
    """The station the step goes to: the target tray for Place."""
    target: Pose | None = None
    extras: dict = field(default_factory=dict)


class Skill(Protocol):
    name: str
    strategy: Strategy
    device: str

    def start(self, ctx: CycleContext) -> None:
        """Begin the motion. Must return quickly."""

    def poll(self) -> SkillStatus:
        """Progress, called every tick. Must return quickly."""

    def cancel(self) -> None:
        """Stop the motion and hold the arm. Safe at any time, also when
        nothing runs."""


@dataclass
class FakeSkill:
    """Scripted skill for tests and the laptop demo mode.

    Each start takes the next outcome (the last one repeats) and reports it
    after ``ticks`` polls.
    """

    name: str
    strategy: Strategy = Strategy.LEARNED
    device: str = "CPU"
    outcomes: list[SkillStatus] = field(default_factory=lambda: [DONE])
    ticks: int = 1
    starts: int = 0
    cancels: int = 0
    last_ctx: CycleContext | None = None
    _left: int = 0
    _outcome: SkillStatus = DONE
    _running: bool = False

    def start(self, ctx: CycleContext) -> None:
        index = min(self.starts, len(self.outcomes) - 1)
        self._outcome = self.outcomes[index]
        self.starts += 1
        self.last_ctx = ctx
        self._left = self.ticks
        self._running = True

    def poll(self) -> SkillStatus:
        if not self._running:
            return failed(FailReason.CANCELLED)
        if self._left > 0:
            self._left -= 1
            return RUNNING
        self._running = False
        return self._outcome

    def cancel(self) -> None:
        if self._running:
            self.cancels += 1
        self._running = False
