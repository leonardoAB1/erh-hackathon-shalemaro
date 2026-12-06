"""Runs a motion step: learned skill first, classical fallback.

Each motion step has a chain: a learned skill (ACT, VLA) and a classical
fallback (pose estimation and IK, or a taught pose). The supervisor starts
the first allowed skill, watches it with the monitors every tick and, when
it fails, starts the next one. Every switch is reported with its reason.

After ``fallback_after`` learned failures of a step in one run, the step
goes straight to its fallback until ``reset_learning`` is called.

The fallback can take over at any moment: a monitor (stall, joint limit,
pose error) or the operator (``take_over``) cancels the learned skill and
the fallback starts in the same tick. It gets a handover in
``CycleContext.extras``: the learned skill's last status and progress,
and whether the jaws hold the block, so it can finish from where the arm
is.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

from shalemaro.contracts import FailReason, Strategy, StrategyMode
from shalemaro.fsm import Step
from shalemaro.skills import (
    GRASPED,
    HANDOVER,
    CycleContext,
    Handover,
    Skill,
    SkillState,
    SkillStatus,
)

DEFAULT_TIMEOUT_S = 30.0
DEFAULT_FALLBACK_AFTER = 3

Monitor = Callable[[CycleContext, Skill, float], FailReason | None]
"""Called every tick with the step's context, the running skill and the
seconds since it started. Returns a reason to fail it, or None."""


@dataclass
class Chain:
    step: Step
    learned: Skill | None = None
    fallback: Skill | None = None
    timeout_s: float = DEFAULT_TIMEOUT_S


@dataclass(frozen=True)
class Attempt:
    """One finished try of one skill."""

    step: Step
    skill: str
    strategy: Strategy
    device: str
    status: SkillStatus
    duration_s: float


@dataclass(frozen=True)
class Outcome:
    """The result of a whole motion step."""

    ok: bool
    attempts: tuple[Attempt, ...]

    @property
    def last(self) -> Attempt | None:
        return self.attempts[-1] if self.attempts else None

    @property
    def fell_back(self) -> bool:
        return len(self.attempts) > 1


@dataclass
class Supervisor:
    chains: dict[Step, Chain]
    monitors: list[Monitor] = field(default_factory=list)
    fallback_after: int = DEFAULT_FALLBACK_AFTER
    modes: dict[Step, StrategyMode] = field(default_factory=dict)
    on_attempt: Callable[[Attempt, Skill | None], None] | None = None
    """Called when an attempt ends, with the skill that runs next."""
    grasp_probe: Callable[[], bool | None] | None = None
    """Whether the jaws hold a block now, for the handover."""
    learned_failures: dict[Step, int] = field(default_factory=dict)
    _queue: list[Skill] = field(default_factory=list)
    _current: Skill | None = None
    _ctx: CycleContext | None = None
    _started: float = 0.0
    _attempts: list[Attempt] = field(default_factory=list)

    @property
    def current(self) -> Skill | None:
        return self._current

    @property
    def busy(self) -> bool:
        return self._current is not None

    @property
    def can_take_over(self) -> bool:
        """A learned skill drives the step and a fallback is queued."""
        return (
            self._current is not None
            and self._current.strategy is Strategy.LEARNED
            and bool(self._queue)
        )

    def take_over(
        self, now: float, reason: FailReason = FailReason.TAKE_OVER
    ) -> bool:
        """Cancel the learned skill and start the fallback now."""
        if not self.can_take_over or self._current is None:
            return False
        skill = self._current
        skill.cancel()
        self._end_attempt(
            skill,
            SkillStatus(SkillState.FAILED, reason),
            now - self._started,
            now,
        )
        return True

    def mode(self, step: Step) -> StrategyMode:
        return self.modes.get(step, StrategyMode.AUTO)

    def order(self, step: Step, skip_learned: bool = False) -> list[Skill]:
        """Skills to try for a step, in order."""
        chain = self.chains[step]
        mode = self.mode(step)
        learned = chain.learned
        # A classical skill swapped into the learned slot (depth pick)
        # still runs when only classical skills may.
        is_learned = learned is not None and (
            learned.strategy is Strategy.LEARNED
        )
        if is_learned and (
            mode is StrategyMode.CLASSICAL_ONLY
            or skip_learned
            or self.learned_failures.get(step, 0) >= self.fallback_after
        ):
            learned = None
        fallback = chain.fallback
        if mode is StrategyMode.LEARNED_ONLY and chain.learned is not None:
            fallback = None
        return [s for s in (learned, fallback) if s is not None]

    def begin(
        self, ctx: CycleContext, now: float, skip_learned: bool = False
    ) -> None:
        self.cancel()
        self._ctx = ctx
        self._attempts = []
        self._queue = self.order(ctx.step, skip_learned)
        self._next(now)

    def begin_skill(self, skill: Skill, ctx: CycleContext, now: float) -> None:
        """Run one skill for the step, with no fallback: a test from the
        HMI. Cancel, the monitors and the step's timeout work as in
        ``begin``."""
        self.cancel()
        self._ctx = ctx
        self._attempts = []
        self._queue = [skill]
        self._next(now)

    def _next(self, now: float) -> None:
        self._current = self._queue.pop(0) if self._queue else None
        if self._current is not None and self._ctx is not None:
            self._started = now
            self._current.start(self._ctx)

    def tick(self, now: float) -> Outcome | None:
        """Advance; returns the outcome once the step is over."""
        if self._ctx is None:
            return None
        if self._current is None:
            return self._finish(ok=False)
        skill, ctx = self._current, self._ctx
        elapsed = now - self._started
        status = skill.poll()
        if status.state is SkillState.RUNNING:
            reason = self._watch(ctx, skill, elapsed)
            if reason is None:
                return None
            skill.cancel()
            status = SkillStatus(SkillState.FAILED, reason)
        return self._end_attempt(skill, status, elapsed, now)

    def _end_attempt(
        self, skill: Skill, status: SkillStatus, elapsed: float, now: float
    ) -> Outcome | None:
        ctx = self._ctx
        if ctx is None:
            return None
        attempt = Attempt(
            ctx.step, skill.name, skill.strategy, skill.device, status, elapsed
        )
        self._attempts.append(attempt)
        if status.state is SkillState.DONE:
            self._report(attempt, None)
            return self._finish(ok=True)
        if skill.strategy is Strategy.LEARNED:
            step = ctx.step
            self.learned_failures[step] = self.learned_failures.get(step, 0) + 1
        if self._queue:
            self._handover(ctx, skill, status)
        self._next(now)
        self._report(attempt, self._current)
        if self._current is None:
            return self._finish(ok=False)
        return None

    def _handover(
        self, ctx: CycleContext, skill: Skill, status: SkillStatus
    ) -> None:
        grasped = None
        if self.grasp_probe is not None:
            try:
                grasped = self.grasp_probe()
            except Exception:  # noqa: BLE001 - unknown, the fallback checks
                grasped = None
        progress = str(getattr(skill, "phase", "") or "")
        ctx.extras[HANDOVER] = Handover(skill.name, status, progress, grasped)
        if grasped is not None:
            ctx.extras[GRASPED] = grasped

    def _watch(
        self, ctx: CycleContext, skill: Skill, elapsed: float
    ) -> FailReason | None:
        if elapsed > self.chains[ctx.step].timeout_s:
            return FailReason.TIMEOUT
        if getattr(skill, "unmonitored", False):
            # A best-effort pose move (``policy.start_pose``) never fails.
            return None
        # A skill in phases (``StartPoseSkill``) shows the monitors the
        # one that moves the arm now.
        moving = getattr(skill, "active", skill)
        for monitor in self.monitors:
            reason = monitor(ctx, moving, elapsed)
            if reason is not None:
                return reason
        return None

    def _report(self, attempt: Attempt, following: Skill | None) -> None:
        if self.on_attempt is not None:
            self.on_attempt(attempt, following)

    def _finish(self, ok: bool) -> Outcome:
        outcome = Outcome(ok, tuple(self._attempts))
        self._ctx = None
        self._current = None
        self._queue = []
        return outcome

    def cancel(self) -> None:
        if self._current is not None:
            self._current.cancel()
        self._current = None
        self._queue = []
        self._ctx = None

    def reset_learning(self) -> None:
        self.learned_failures.clear()
