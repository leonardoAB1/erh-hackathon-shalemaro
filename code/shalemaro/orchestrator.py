"""Closed loop: perceive, detect, decide, act.

The orchestrator owns the run layer and the cycle layer (``shalemaro.fsm``).
It is driven by ``tick()`` about 20 times a second and by operator
commands; both return quickly. Motion goes through the supervisor's skills,
perception and detection through the ``Cell``. ``snapshot()`` is what the
HMI draws.

One cycle: survey, pick, check grasp, identify, inspect, decide (ask when
unsure), place, home, log. A pick is retried after a fresh survey. When the
machine holds by itself it names the cause, raises an alarm that says what
to do, and goes on only when the operator resumes.
"""

import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from shalemaro import cell_tests
from shalemaro.bench.paths import monitor_dir
from shalemaro.bench.scoreboard import Scoreboard
from shalemaro.bench.timing import STEP_COLUMNS, STEPS_FILE, append_row
from shalemaro.config import OPERATOR_ID, CellConfig, Rules
from shalemaro.contracts import (
    Alarm,
    Block,
    BlockView,
    DeviceHealth,
    Event,
    EventKind,
    Metrics,
    Pose,
    Priority,
    Question,
    Snapshot,
    Station,
    StationRole,
    StationStatus,
    StepView,
    Strategy,
    StrategyMode,
    TestResult,
    TestsView,
    Verdict,
)
from shalemaro.detect.result import BAD, GOOD, DefectResult
from shalemaro.fsm import WHY_NOT, Command, Mode, RunState, Step, allowed
from shalemaro.models import ModelError, Registry, Task
from shalemaro.skills import CycleContext, Skill
from shalemaro.supervisor import Attempt, Chain, Outcome, Supervisor

EVENT_HISTORY = 50
HOUSEKEEPING_PERIOD_S = 1.0
"""How often ``housekeeping`` runs while no motion step does."""
BOWLS: dict[StationRole, str] = {
    StationRole.GOOD_TRAY: GOOD,
    StationRole.BAD_TRAY: BAD,
    StationRole.DEFECT_TRAY: BAD,
}
"""Which bowl a block ends up in, from the role of its target station."""
MS_PER_S = 1e3
CYCLES_FILE = "cycles.csv"
CYCLE_COLUMNS = [
    "start_utc",
    "end_utc",
    "cycle",
    "brick",
    "score",
    "threshold",
    "verdict",
    "asked",
    "defect_type",
    "station",
    "grasp_attempts",
    "pick_strategy",
    "place_strategy",
    "fallbacks",
    "duration_s",
]

STEP_STATION_ROLE: dict[Step, StationRole] = {
    Step.SURVEY: StationRole.PICK_AREA,
    Step.PICK: StationRole.PICK_AREA,
    Step.CHECK_GRASP: StationRole.GRIPPER,
    Step.IDENTIFY: StationRole.INSPECT,
    Step.INSPECT: StationRole.INSPECT,
    Step.DECIDE: StationRole.INSPECT,
    Step.ASK: StationRole.OPERATOR,
    Step.HOME: StationRole.HOME,
    Step.LOG: StationRole.HOME,
}
"""Where each step happens; Place goes to the target tray."""

STEP_TASKS: dict[Step, Task] = {Step.PICK: Task.PICK}
"""Motion steps whose learned skill comes from the model registry; Place
picks its task by the target tray."""
SKIP_TO: dict[Step, Step] = {
    Step.SURVEY: Step.IDENTIFY,
    Step.PICK: Step.IDENTIFY,
    Step.CHECK_GRASP: Step.IDENTIFY,
    Step.IDENTIFY: Step.INSPECT,
    Step.INSPECT: Step.DECIDE,
    Step.DECIDE: Step.PLACE,
    Step.ASK: Step.PLACE,
    Step.PLACE: Step.HOME,
    Step.HOME: Step.LOG,
}
"""Where Skip goes from each station: the rest of the process. Skipping
the pick means the operator handed the block to the gripper."""

MARKET_TASKS = (Task.PICK, Task.PLACE_GOOD, Task.PLACE_BAD)
"""Tasks whose model the market switches between blocks."""

FALLBACK_TASKS: dict[Step, Task] = {
    Step.PICK: Task.PICK_FALLBACK,
    Step.PLACE: Task.PLACE_FALLBACK,
}
"""Motion steps whose classical fallback the registry can swap; its ``ik``
candidate keeps the station's own skill."""

REQUIRED_SEEN = (
    StationRole.PICK_AREA,
    StationRole.GOOD_TRAY,
    StationRole.BAD_TRAY,
)
"""Stations a cycle cannot start without."""


@dataclass
class Survey:
    """What the overhead camera sees at the start of a cycle."""

    tags: dict[int, Pose] = field(default_factory=dict)
    """Tray tags seen, by id."""
    pick_area: Pose | None = None
    blocks: list[Block] = field(default_factory=list)


class Cell(Protocol):
    """Perception and detection of the cell. Calls are short and blocking.

    Raising an exception faults the run.
    """

    def survey(self) -> Survey: ...

    def holding_block(self) -> bool: ...

    def identify(self) -> str | None:
        """Brick type of the held block, None if unknown."""

    def inspect(self, brick: str | None) -> DefectResult: ...

    def emergency_stop(self) -> None:
        """Cancel every motion and release torque."""

    # Optional: ``reset()``, called on Reset to bring the cell back after an
    # emergency stop (reconnect the arm). Raising keeps the run aborted.


@dataclass
class CycleRecord:
    start_utc: datetime
    end_utc: datetime
    cycle: int
    view: BlockView
    asked: bool
    pick_strategy: str
    place_strategy: str
    fallbacks: int
    duration_s: float


def log_cycle(record: CycleRecord, out_dir: Path | None = None) -> None:
    """Appends one finished cycle to ``cycles.csv``."""
    view = record.view
    row = {
        "start_utc": record.start_utc.isoformat(timespec="milliseconds"),
        "end_utc": record.end_utc.isoformat(timespec="milliseconds"),
        "cycle": record.cycle,
        "brick": view.brick or "",
        "score": "" if view.score is None else round(view.score, 4),
        "threshold": "" if view.threshold is None else view.threshold,
        "verdict": view.verdict.value if view.verdict else "",
        "asked": record.asked,
        "defect_type": view.defect_type or "",
        "station": view.target_station or "",
        "grasp_attempts": view.grasp_attempts,
        "pick_strategy": record.pick_strategy,
        "place_strategy": record.place_strategy,
        "fallbacks": record.fallbacks,
        "duration_s": round(record.duration_s, 3),
    }
    append_row((out_dir or monitor_dir()) / CYCLES_FILE, CYCLE_COLUMNS, row)


def log_timing(
    model: str,
    device: str,
    precision: str,
    duration_ms: float,
    out_dir: Path | None = None,
) -> None:
    """Appends one timed step to ``steps.csv`` (same file as
    ``bench.timing.step``)."""
    append_row(
        (out_dir or monitor_dir()) / STEPS_FILE,
        STEP_COLUMNS,
        {
            "time_utc": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "model": model,
            "device": device,
            "precision": precision,
            "duration_ms": round(duration_ms, 3),
        },
    )


Timing = Callable[[str, str, str, float], None]
UNKNOWN_TRUTH = "unknown"
"""``set_truth`` value that clears the truth."""


class Truth(Protocol):
    """What the blocks now in the pick area really are: the same source
    the cycle logger reads for ``trials.csv`` (``hmi.truth.TruthFile``)."""

    def get(self) -> str | None: ...

    def set(self, truth: str | None) -> None: ...


class Orchestrator:
    def __init__(
        self,
        config: CellConfig,
        cell: Cell,
        skills: dict[Step, tuple[Skill | None, Skill | None]],
        clock: Callable[[], float] = time.monotonic,
        on_cycle: Callable[[CycleRecord], None] | None = None,
        on_timing: Timing | None = None,
        on_set_device: Callable[[str, str], bool] | None = None,
        registry: Registry | None = None,
        bench: cell_tests.TestBench | None = None,
        truth: Truth | None = None,
        housekeeping: Callable[[], str | None] | None = None,
    ) -> None:
        self.config = config
        self.rules: Rules = config.rules
        self.cell = cell
        self.clock = clock
        self.on_cycle = on_cycle
        self.on_timing = on_timing
        self.on_set_device = on_set_device
        self.registry = registry
        self.scoreboard = Scoreboard()
        self.market = True
        """Between blocks, switch each motion task to its best model."""
        """Tries and wins per model; the station gives it a file."""
        self._model_names: dict[str, tuple[str, str]] = {}
        """Skill name to (task, model name) of the attempt being run."""
        self.bench = bench
        self.housekeeping = housekeeping
        """Called from ``tick`` about once a second while no motion runs,
        for example to reload a changed calibration. A text it returns
        goes in the events."""
        self._housekept = float("-inf")
        self.pose_saver: Callable[[str], str] | None = None
        """Saves the arm's joints now as a named pose; returns what it
        did. None where poses cannot be saved."""
        self.last_test: TestResult | None = None
        self._test = ""
        self._test_skill: Skill | None = None
        self._test_started = 0.0
        self.truth = truth
        self.stations: dict[str, Station] = {s.id: s for s in config.stations}
        self.supervisor = Supervisor(
            chains={
                step: Chain(step, learned, fallback, config.timeout(step))
                for step, (learned, fallback) in skills.items()
            },
            fallback_after=config.fallback_after,
            modes=dict(config.strategy_modes),
            on_attempt=self._on_attempt,
        )
        self._own_fallbacks = {
            step: chain.fallback
            for step, chain in self.supervisor.chains.items()
        }
        """The station's classical skill per step, for an ``ik``
        fallback candidate."""
        self.run_state = RunState.IDLE
        self.mode = Mode.STEP
        self.step: Step | None = None
        self.cause = ""
        self.cycle_index = 0
        self.counts: dict[str, int] = {}
        self.alarms: dict[str, Alarm] = {}
        self.events: deque[Event] = deque(maxlen=EVENT_HISTORY)
        self.devices: list[DeviceHealth] = []
        self.metrics: Metrics | None = None
        self._clear_cycle()

    # --- state of one cycle -------------------------------------------

    def _clear_cycle(self) -> None:
        self.block: Block | None = None
        self.view: BlockView | None = None
        self.result: DefectResult | None = None
        self.question: Question | None = None
        self.target: Station | None = None
        self._relooks = 0
        self._asked = False
        self._motion = False
        self._resume_step: Step | None = None
        self._done_steps: list[Step] = []
        self._views: dict[Step, StepView] = {}
        self._strategies: dict[Step, str] = {}
        self._fallbacks = 0
        self._cycle_started = 0.0
        self._cycle_started_utc = datetime.now(UTC)
        for station in self.stations.values():
            station.status = StationStatus.UPCOMING

    # --- helpers ------------------------------------------------------

    def _event(self, kind: EventKind, text: str, **kwargs: Any) -> None:
        self.events.append(Event(self.clock(), kind, text, **kwargs))

    def _by_role(self, role: StationRole) -> Station | None:
        for station in self.stations.values():
            if station.role is role:
                return station
        return None

    def station_for(self, step: Step) -> Station | None:
        if step is Step.PLACE:
            return self.target
        return self._by_role(STEP_STATION_ROLE[step])

    def _raise(
        self, key: str, priority: Priority, text: str, action: str
    ) -> None:
        if key not in self.alarms or not self.alarms[key].active:
            self.alarms[key] = Alarm(key, priority, text, action, self.clock())
            self._event(EventKind.ALARM, text)

    def _clear_alarms(self) -> None:
        """Causes are gone: alarms go inactive, and leave once seen."""
        for alarm in self.alarms.values():
            alarm.active = False
        self.alarms = {k: a for k, a in self.alarms.items() if not a.acked}

    def _time(self, model: str, device: str, duration_s: float) -> None:
        if self.on_timing is not None:
            self.on_timing(model, device, "", duration_s * MS_PER_S)

    # --- commands -----------------------------------------------------

    def command(self, name: str, **args: Any) -> tuple[bool, str]:
        """Applies an operator command. Returns (accepted, why not)."""
        try:
            command = Command(name)
        except ValueError:
            return False, f"Unknown command {name!r}"
        if not allowed(command, self.run_state):
            return False, WHY_NOT[command]
        handler = getattr(self, f"_cmd_{command.value}")
        result = handler(**args)
        self._event(EventKind.COMMAND, command.value)
        return result if result is not None else (True, "")

    def _cmd_start(self) -> None:
        self._begin_run(Mode.AUTO)

    def _cmd_step(self) -> None:
        self._begin_run(Mode.STEP)

    def _begin_run(self, mode: Mode) -> None:
        self.mode = mode
        self.cause = ""
        self._clear_alarms()
        self._warm_models()
        self.run_state = RunState.RUNNING
        self._event(EventKind.RUN, f"Run started ({mode.value})")
        self._new_cycle()

    def _cmd_pause(self) -> None:
        if self._test:
            self.supervisor.cancel()
            self._motion = False
            self._end_test(False, "Paused: the arm holds where it is")
            return
        self.supervisor.cancel()
        self._resume_step = self.step
        self._motion = False
        self.run_state = RunState.HOLDING
        self.cause = "Paused by the operator"

    def _cmd_skip_step(self) -> tuple[bool, str] | None:
        """Leave the current station and go on with the rest of the
        process. A paused run skips the station it would resume at."""
        held = self.run_state is RunState.HELD
        step = (self._resume_step or Step.SURVEY) if held else self.step
        target = SKIP_TO.get(step) if step is not None else None
        if target is None:
            return False, "Nothing to skip here"
        self.supervisor.cancel()
        self._motion = False
        self.question = None
        if held:
            self._clear_alarms()
            self._resume_step = None
            self.cause = ""
            self.run_state = RunState.RUNNING
        self._event(
            EventKind.FALLBACK, f"Skipped {step.value}: on to {target.value}"
        )
        if step is Step.SURVEY or step is Step.PICK:
            if self.view is not None:
                self.view.grasp_attempts = 0
        self._enter(target)
        return None

    def _cmd_resume(self) -> None:
        self.cause = ""
        self._clear_alarms()
        self.run_state = RunState.RUNNING
        step = self._resume_step or Step.SURVEY
        self._resume_step = None
        if step is Step.ASK and self.question is not None:
            self.step = step
            return
        self._enter(step)

    def _cmd_stop(self) -> None:
        self._abort_test("Stopped by the operator")
        self.supervisor.cancel()
        self.question = None
        self.cause = "Stopped by the operator"
        if Step.HOME not in self.supervisor.chains:
            self.run_state = RunState.STOPPED
            return
        self.run_state = RunState.STOPPING
        self._enter_motion(Step.HOME)

    def _cmd_estop(self) -> None:
        self._abort_test("Emergency stop")
        self.supervisor.cancel()
        self._motion = False
        self.question = None
        self.run_state = RunState.ABORTED
        self.cause = "Emergency stop"
        self._raise(
            "estop",
            Priority.HIGH,
            "Emergency stop: arm torque released",
            "Clear the cell, then press Reset",
        )
        try:
            self.cell.emergency_stop()
        except Exception as error:  # noqa: BLE001 - keep the stop going
            self._event(EventKind.ALARM, f"Emergency stop: {error}")

    def _cmd_reset(self) -> None:
        self.supervisor.cancel()
        self.supervisor.reset_learning()
        self._clear_alarms()
        self._clear_cycle()
        self.step = None
        reconnect = getattr(self.cell, "reset", None)
        if reconnect is not None:
            try:
                reconnect()
            except Exception as error:  # noqa: BLE001 - shown as an alarm
                self.run_state = RunState.ABORTED
                self.cause = f"Reset failed: {error}"
                self._raise(
                    "reset",
                    Priority.HIGH,
                    self.cause,
                    "Check Studio and the arm, then press Reset again",
                )
                return
        self.cause = ""
        self.run_state = RunState.IDLE

    def _cmd_ack(self, alarm_id: str | None = None) -> None:
        for key, alarm in self.alarms.items():
            if alarm_id is None or key == alarm_id:
                alarm.acked = True
        self.alarms = {
            k: a for k, a in self.alarms.items() if a.active or not a.acked
        }

    def _cmd_answer(self, answer: str) -> tuple[bool, str] | None:
        if self.question is None or self.step is not Step.ASK:
            return False, WHY_NOT[Command.ANSWER]
        verdict = Verdict(answer)
        self.question = None
        self._event(
            EventKind.VERDICT,
            f"Operator: {verdict.value}",
            step=Step.ASK,
            strategy=Strategy.OPERATOR,
        )
        self._route(verdict)
        return None

    def _cmd_set_strategy(self, step: str, mode: str) -> None:
        self.supervisor.modes[Step(step)] = StrategyMode(mode)

    def _cmd_set_device(self, model: str, device: str) -> tuple[bool, str]:
        if self.registry is not None and model in set(Task):
            return self._change_model(
                Task(model), lambda r: r.set_device(model, device)
            )
        if self.on_set_device is None:
            return False, "Device switching is not available"
        if not self.on_set_device(model, device):
            return False, f"{model} cannot run on {device}"
        return True, ""

    def _cmd_swap_model(self, task: str, model: str) -> tuple[bool, str]:
        if self.registry is None:
            return False, "Model swapping is not available"
        return self._change_model(Task(task), lambda r: r.swap(task, model))

    def _change_model(
        self, task: Task, change: Callable[[Registry], Any]
    ) -> tuple[bool, str]:
        """Swap or move a model between cycles, and load it while idle."""
        registry = self.registry
        if registry is None:
            return False, "Model swapping is not available"
        busy = (self._step_task(self.step), FALLBACK_TASKS.get(self.step))
        if self.supervisor.busy and task in busy:
            return False, f"Wait until {task.value} has finished"
        try:
            change(registry)
            if self._is_motion_task(task):
                registry.get(task)
        except ModelError as error:
            self._event(EventKind.ALARM, str(error))
            return False, str(error)
        spec = registry.active(task)
        self._event(
            EventKind.COMMAND, f"{task.value}: {spec.name} on {spec.device}"
        )
        return True, ""

    @staticmethod
    def _is_motion_task(task: Task) -> bool:
        return task is not Task.ANOMALY

    def _step_task(self, step: Step | None) -> Task | None:
        """The registry task of a motion step; Place by its target tray."""
        if step is Step.PLACE:
            good = self.target is not None and (
                self.target.role is StationRole.GOOD_TRAY
            )
            return Task.PLACE_GOOD if good else Task.PLACE_BAD
        return STEP_TASKS.get(step) if step is not None else None

    def _warm_models(self) -> None:
        """Build the active learned models before a run, while idle."""
        if self.registry is None:
            return
        for task in self.registry.tasks():
            if self._is_motion_task(task) and self.registry.is_learned(task):
                try:
                    self.registry.get(task)
                except ModelError as error:
                    self._event(EventKind.ALARM, str(error))

    def _use_registry(self, step: Step) -> None:
        """Put the active model of the step's task into its chain, and the
        active fallback. Only a model built while idle is used; otherwise
        the classical skill."""
        registry = self.registry
        if registry is None or step not in self.supervisor.chains:
            return
        chain = self.supervisor.chains[step]
        fallback_task = FALLBACK_TASKS.get(step)
        if fallback_task is not None and fallback_task in registry.tasks():
            chain.fallback = (
                registry.cached(fallback_task) or self._own_fallbacks[step]
            )
            if chain.fallback is not None:
                self._model_names[chain.fallback.name] = (
                    fallback_task.value,
                    registry.active(fallback_task).name,
                )
        task = self._step_task(step)
        if task is None or task not in registry.tasks():
            return
        chain.learned = registry.cached(task)
        if chain.learned is not None:
            self._model_names[chain.learned.name] = (
                task.value,
                registry.active(task).name,
            )
        if chain.learned is None and registry.is_learned(task):
            self._event(
                EventKind.FALLBACK,
                f"{registry.active(task).name} is not loaded: classical",
                step=step,
            )
        same = (
            fallback_task is not None
            and fallback_task in registry.tasks()
            and registry.is_learned(fallback_task)
            and registry.active(fallback_task).name
            == registry.active(task).name
        )
        if same:
            # The same classical skill as the fallback: run it once.
            chain.learned = None

    def _cmd_set_truth(self, truth: str) -> tuple[bool, str]:
        """The operator says what the blocks now in the pick area are;
        every block logged from now on gets this truth."""
        if truth not in (GOOD, BAD, UNKNOWN_TRUTH):
            return False, f"Truth must be {GOOD}, {BAD} or {UNKNOWN_TRUTH}"
        if self.truth is None:
            return False, "Truth logging is not available"
        self.truth.set(None if truth == UNKNOWN_TRUTH else truth)
        return True, ""

    def _cmd_take_over(self) -> tuple[bool, str] | None:
        """Hand the running motion step to its fallback now."""
        if not self._motion or not self.supervisor.take_over(self.clock()):
            return False, WHY_NOT[Command.TAKE_OVER]
        return None

    def _cmd_bind_tag(
        self, tag: int, role: str, defect_type: str | None = None
    ) -> tuple[bool, str] | None:
        station = next(
            (s for s in self.stations.values() if s.tag == tag), None
        )
        if station is None:
            return False, f"No station has tag {tag}"
        station.role = StationRole(role)
        station.defect_type = defect_type
        return None

    # --- tests from the HMI (``cell_tests``) ---------------------------

    def _cmd_run_test(
        self, test: str, target: str | None = None
    ) -> tuple[bool, str] | None:
        """Run one test (``cell_tests``). ``target`` is a station id for the
        hover test."""
        if self.bench is None:
            return False, "Tests are not available"
        try:
            if test == cell_tests.CALIB_CHECK:
                self._check_calibration()
                return None
            if test not in cell_tests.MOTION_TESTS:
                return False, f"Unknown test {test!r}"
            self._start_test(test, target)
        except Exception as error:  # noqa: BLE001 - shown on the panel
            self._test_result(test, False, str(error))
            return False, str(error)
        return None

    def _cmd_recalibrate(self) -> tuple[bool, str] | None:
        if self.bench is None:
            return False, "Tests are not available"
        try:
            self.bench.recalibrate()
        except cell_tests.TestError as error:
            return False, str(error)
        self._event(EventKind.RUN, "Recalibration started")
        return None

    def _cmd_install_calibration(self) -> tuple[bool, str] | None:
        if self.bench is None:
            return False, "Tests are not available"
        try:
            done = self.bench.install()
        except cell_tests.TestError as error:
            return False, str(error)
        self._event(EventKind.RUN, done)
        return None

    def _cmd_save_pose(self, pose: str) -> tuple[bool, str] | None:
        """Save where the arm is now as ``[poses.<pose>]`` (Save pose)."""
        if self.pose_saver is None:
            return False, "Saving poses is not available"
        try:
            done = self.pose_saver(str(pose))
        except Exception as error:  # noqa: BLE001 - shown to the operator
            return False, str(error)
        self._event(EventKind.RUN, done)
        return None

    def _check_calibration(self) -> None:
        assert self.bench is not None
        start = self.clock()
        gap = self.bench.tag_gap_m()
        ok = gap <= cell_tests.GAP_OK_M
        self._test_result(
            cell_tests.CALIB_CHECK,
            ok,
            f"Gripper tag {gap * MS_PER_S:.0f} mm from where FK puts it",
            duration_s=self.clock() - start,
            tag_gap_mm=gap * MS_PER_S,
        )

    def _start_test(self, name: str, target: str | None) -> None:
        """Start a motion test as a one-step run of its own."""
        assert self.bench is not None
        step = cell_tests.MOTION_TESTS[name]
        skill: Skill | None = None
        station: Station | None = None
        block: Block | None = None
        pose: Pose | None = None
        if name == cell_tests.HOVER:
            station = self._hover_station(target)
            pose = station.pose
            skill = self.bench.hover_skill()
        elif name == cell_tests.PICK:
            block = self._test_block()
            station = self._by_role(StationRole.PICK_AREA)
            pose = block.pose
        elif name in cell_tests.PLACE_ROLES:
            station = self._by_role(cell_tests.PLACE_ROLES[name])
            if station is None or station.pose is None:
                raise cell_tests.TestError("That tray has not been seen yet")
            pose = station.pose
        else:
            station = self._by_role(StationRole.HOME)
        if step not in self.supervisor.chains:
            raise cell_tests.TestError(f"No skill for {step.value}")
        self._clear_cycle()
        self._clear_alarms()
        self.cause = ""
        self.mode = Mode.STEP
        self.run_state = RunState.RUNNING
        self.step = step
        self.block = block
        if step is Step.PLACE:
            self.target = station
        self._test = name
        self._test_started = self.clock()
        self._views[step] = StepView(
            step, station.id if station else "", StationStatus.ACTIVE
        )
        self._event(EventKind.RUN, f"Test started: {name}")
        ctx = CycleContext(step, block, station, pose)
        self._motion = True
        if skill is not None:
            self._test_skill = skill
            self.supervisor.begin_skill(skill, ctx, self.clock())
        else:
            self._warm_models()
            self._use_registry(step)
            self.supervisor.begin(ctx, self.clock())
        current = self.supervisor.current
        view = self._views[step]
        if current is not None:
            view.strategy = current.strategy
            view.skill = current.name
            view.device = current.device

    def _hover_station(self, target: str | None) -> Station:
        station = self.stations.get(target or "")
        if station is None:
            station = self._by_role(StationRole.PICK_AREA)
        if station is None or station.role not in cell_tests.HOVER_ROLES:
            raise cell_tests.TestError("Choose the pick area or a tray")
        if station.pose is None:
            self._survey_for_test()
        if station.pose is None:
            raise cell_tests.TestError(f"{station.label} not seen")
        return station

    def _test_block(self) -> Block:
        survey = self._survey_for_test()
        if not survey.blocks:
            raise cell_tests.TestError("No block in the pick area")
        return survey.blocks[0]

    def _survey_for_test(self) -> Survey:
        """A survey that updates the stations, outside a cycle."""
        survey = self.cell.survey()
        for station in self.stations.values():
            if station.tag is not None:
                pose = survey.tags.get(station.tag)
                station.seen = pose is not None
                station.pose = pose or station.pose
            elif station.role is StationRole.PICK_AREA:
                station.seen = survey.pick_area is not None
                station.pose = survey.pick_area or station.pose
                station.count = len(survey.blocks)
        return survey

    def _after_test(self, outcome: Outcome) -> None:
        last = outcome.last
        skill = self._test_skill
        reach = getattr(skill, "reach_error_m", None)
        gap = getattr(skill, "tag_gap_m", None)
        if outcome.ok:
            message = "Done"
            if reach is not None:
                message = f"Reached within {reach * MS_PER_S:.0f} mm"
        else:
            reason = (
                last.status.reason.value if last and last.status.reason else ""
            )
            detail = last.status.detail if last else ""
            message = f"Failed: {reason} {detail}".strip()
        self._end_test(
            outcome.ok,
            message,
            reach_error_mm=None if reach is None else reach * MS_PER_S,
            tag_gap_mm=None if gap is None else gap * MS_PER_S,
        )

    def _end_test(self, ok: bool, message: str, **figures: Any) -> None:
        name = self._test
        if self.step is not None:
            view = self._views.get(self.step)
            if view is not None:
                view.status = StationStatus.DONE
        self._test_result(
            name,
            ok,
            message,
            duration_s=self.clock() - self._test_started,
            **figures,
        )
        self._test = ""
        self._test_skill = None
        self.run_state = RunState.STOPPED
        self.cause = f"Test {name}: {message}"
        self.step = None

    def _abort_test(self, why: str) -> None:
        """A test interrupted by Stop, Emergency stop or a fault: record
        it. The caller goes on with its usual handling."""
        if not self._test:
            return
        self._test_result(
            self._test,
            False,
            why,
            duration_s=self.clock() - self._test_started,
        )
        self._test = ""
        self._test_skill = None

    def _test_result(
        self, name: str, ok: bool, message: str, **figures: Any
    ) -> None:
        self.last_test = TestResult(name, ok, message, time.time(), **figures)
        self._event(
            EventKind.RUN if ok else EventKind.ALARM,
            f"Test {name}: {message}",
        )

    def _tests_view(self) -> TestsView:
        if self.bench is None:
            return TestsView()
        return TestsView(
            calibration=self.bench.calibration(),
            last=self.last_test,
            recal=self.bench.recalibration(),
            running=self._test,
            available=True,
        )

    # --- run layer ----------------------------------------------------

    def _hold(self, key: str, text: str, action: str, resume: Step) -> None:
        self.supervisor.cancel()
        self._motion = False
        self._resume_step = resume
        self.run_state = RunState.HELD
        self.cause = text
        self._raise(key, Priority.MEDIUM, text, action)
        view = self._views.get(self.step) if self.step else None
        if view is not None:
            view.status = StationStatus.HELD
        if self.step is not None:
            station = self.station_for(self.step)
            if station is not None:
                station.status = StationStatus.HELD

    def _fault(self, error: Exception) -> None:
        self._abort_test(f"Fault: {error}")
        self.supervisor.cancel()
        self._motion = False
        self.run_state = RunState.FAULTED
        step = self.step.value if self.step else "run"
        self.cause = f"{step}: {error}"
        self._raise(
            f"fault_{step}",
            Priority.HIGH,
            f"Fault in {step}: {error}",
            "Fix the device, then press Reset",
        )

    def _end_run(self, why: str) -> None:
        self._event(EventKind.RUN, why)
        self.run_state = RunState.IDLE
        self.cause = why
        self.step = None

    # --- cycle layer --------------------------------------------------

    def _new_cycle(self) -> None:
        self._clear_cycle()
        self.cycle_index += 1
        self._cycle_started = self.clock()
        self._cycle_started_utc = datetime.now(UTC)
        self.view = BlockView(index=self.cycle_index)
        self._enter(Step.SURVEY)

    def _enter(self, step: Step) -> None:
        if self.step is not None and self.step is not step:
            station = self.station_for(self.step)
            if station is not None and station.status is StationStatus.ACTIVE:
                station.status = StationStatus.DONE
        self.step = step
        station = self.station_for(step)
        if station is not None:
            station.status = StationStatus.ACTIVE
        self._views[step] = StepView(
            step, station.id if station else "", StationStatus.ACTIVE
        )
        self._event(EventKind.STEP_STARTED, step.value, step=step)
        if step in self.supervisor.chains:
            self._enter_motion(step)

    def _enter_motion(self, step: Step) -> None:
        station = self.station_for(step)
        target = self.block.pose if step is Step.PICK and self.block else None
        if step is not Step.PICK and station is not None:
            target = station.pose
        ctx = CycleContext(step, self.block, station, target)
        self._use_registry(step)
        skip = (
            step is Step.PICK
            and self.block is not None
            and (not self.block.in_demo_area)
        )
        if skip:
            self._event(
                EventKind.FALLBACK,
                "Block outside the demo area: classical pick",
                step=step,
            )
        self._motion = True
        self.supervisor.begin(ctx, self.clock(), skip_learned=skip)
        current = self.supervisor.current
        view = self._views.get(step)
        if view is not None and current is not None:
            view.strategy = current.strategy
            view.skill = current.name
            view.device = current.device

    def _on_attempt(self, attempt: Attempt, following: Skill | None) -> None:
        self._time(attempt.skill, attempt.device, attempt.duration_s)
        view = self._views.get(attempt.step)
        label = self._score(attempt)
        if attempt.status.reason is None:
            self._event(
                EventKind.STEP_DONE,
                f"{attempt.step.value}: {label} SUCCEEDED in "
                f"{attempt.duration_s:.1f} s",
                step=attempt.step,
                strategy=attempt.strategy,
                duration_ms=attempt.duration_s * MS_PER_S,
            )
            return
        reason = attempt.status.reason
        if following is not None:
            self._fallbacks += 1
            text = (
                f"{attempt.step.value}: {label} FAILED ({reason.value}"
                f"{self._detail(attempt)}), falling back to {following.name}"
            )
            kind = EventKind.FALLBACK
            if view is not None:
                view.strategy = following.strategy
                view.skill = following.name
                view.device = following.device
                view.note = reason.value
        else:
            text = (
                f"{attempt.step.value}: {label} FAILED ({reason.value}"
                f"{self._detail(attempt)})"
            )
            kind = EventKind.STEP_FAILED
        self._event(
            kind,
            text,
            step=attempt.step,
            strategy=attempt.strategy,
            reason=reason,
            duration_ms=attempt.duration_s * MS_PER_S,
        )

    def _score(self, attempt: Attempt) -> str:
        """Record ``attempt`` on the scoreboard; the model's name and its
        record so far, for the event log."""
        task, model = self._model_names.get(
            attempt.skill, (attempt.step.value, attempt.skill)
        )
        reason = attempt.status.reason
        score = self.scoreboard.record(
            task,
            model,
            reason is None,
            attempt.duration_s,
            reason.value if reason is not None else "",
        )
        name = model if model == attempt.skill else f"{model} [{attempt.skill}]"
        return f"{name} ({score.summary()})"

    @staticmethod
    def _detail(attempt: Attempt) -> str:
        detail = attempt.status.detail
        return f": {detail}" if detail else ""

    def _cmd_use_best(self, task: str) -> tuple[bool, str]:
        """Make the best-scoring tried candidate of ``task`` active."""
        if self.registry is None:
            return False, "Model swapping is not available"
        names = [s.name for s in self.registry.candidates(task)]
        best = self.scoreboard.best(task, names)
        if best is None:
            return False, f"No {task} model has been tried yet"
        score = self.scoreboard.score(task, best)
        ok, why = self._cmd_swap_model(task, best)
        if ok:
            self._event(
                EventKind.COMMAND,
                f"Best {task} model: {best} ({score.summary()})",
            )
        return ok, why

    def _cmd_reset_scores(self) -> None:
        self.scoreboard.reset()

    def _cmd_set_market(self, on: bool) -> None:
        self.market = bool(on)
        state = "on" if self.market else "off"
        self._event(EventKind.COMMAND, f"Market {state}")

    def _run_market(self) -> None:
        """After a block: each motion task takes the model the market
        picks (``Scoreboard.market_pick``). A swap that fails keeps the
        old model; the market never stops the run."""
        registry = self.registry
        if not self.market or registry is None:
            return
        for task in MARKET_TASKS:
            if task not in registry.tasks():
                continue
            active = registry.active(task).name
            names = [s.name for s in registry.candidates(task)]
            pick = self.scoreboard.market_pick(task.value, names, active)
            if pick == active:
                continue
            ok, why = self._change_model(
                task, lambda r, t=task, p=pick: r.swap(t, p)
            )
            if ok:
                # A new model starts with a clean slate: the old one's
                # failures must not skip it (``fallback_after``).
                step = Step.PICK if task is Task.PICK else Step.PLACE
                self.supervisor.learned_failures.pop(step, None)
            old = self.scoreboard.score(task.value, active).summary()
            new = self.scoreboard.score(task.value, pick)
            record = new.summary() if new.tries else "not tried yet"
            text = (
                f"Market: {task.value} now {pick} ({record}) instead of "
                f"{active} ({old})"
                if ok
                else f"Market: could not switch {task.value} to {pick}: {why}"
            )
            self._event(EventKind.COMMAND, text)

    def tick(self) -> None:
        """Advances the run by what can be done now. Never blocks long."""
        now = self.clock()
        self._housekeep(now)
        if self.run_state is RunState.HOLDING:
            self.run_state = RunState.HELD
            return
        if self.run_state is RunState.STOPPING:
            outcome = self.supervisor.tick(now)
            if outcome is not None:
                self._motion = False
                self.run_state = RunState.STOPPED
                if not outcome.ok:
                    self.cause = "Stopped, but could not reach Home"
                self.step = None
            return
        if self.run_state is not RunState.RUNNING or self.step is None:
            return
        try:
            if self._motion:
                outcome = self.supervisor.tick(now)
                if outcome is not None:
                    self._motion = False
                    if self._test:
                        self._after_test(outcome)
                    else:
                        self._after_motion(self.step, outcome)
                return
            self._run(self.step)
        except Exception as error:  # noqa: BLE001 - any device error faults
            self._fault(error)

    def _housekeep(self, now: float) -> None:
        if self.housekeeping is None or self.supervisor.busy:
            return
        if now - self._housekept < HOUSEKEEPING_PERIOD_S:
            return
        self._housekept = now
        try:
            text = self.housekeeping()
        except Exception as error:  # noqa: BLE001 - never faults the run
            text = f"Housekeeping: {error}"
        if text:
            self._event(EventKind.RUN, text)

    def _finish_step(self, step: Step, latency_s: float | None = None) -> None:
        view = self._views.get(step)
        if view is not None:
            view.status = StationStatus.DONE
            if latency_s is not None:
                view.latency_ms = latency_s * MS_PER_S
        self._done_steps.append(step)

    def _run(self, step: Step) -> None:
        handler = getattr(self, f"_do_{step.value}")
        handler()

    def _timed(self, step: Step, call: Callable[[], Any]) -> Any:
        start = self.clock()
        value = call()
        elapsed = self.clock() - start
        self._finish_step(step, elapsed)
        self._views[step].strategy = Strategy.VISION
        self._time(step.value, "CPU", elapsed)
        return value

    def _do_survey(self) -> None:
        survey: Survey = self._timed(Step.SURVEY, self.cell.survey)
        for station in self.stations.values():
            if station.tag is not None:
                pose = survey.tags.get(station.tag)
                station.seen = pose is not None
                station.pose = pose or station.pose
            elif station.role is StationRole.PICK_AREA:
                station.seen = survey.pick_area is not None
                station.pose = survey.pick_area or station.pose
                station.count = len(survey.blocks)
            else:
                station.seen = True
        for role in REQUIRED_SEEN:
            if self._missing(role):
                return
        if not survey.blocks:
            self._end_run("Pick area empty")
            return
        # A block in the pick area first: the others (trays, the table
        # edge) are usually out of reach.
        inside = [b for b in survey.blocks if b.in_demo_area]
        self.block = (inside or survey.blocks)[0]
        if self.view is not None:
            self.view.brick = self.block.brick
        self._enter(Step.PICK)

    def _missing(self, role: StationRole) -> bool:
        station = self._by_role(role)
        if station is None or station.seen:
            return False
        station.status = StationStatus.MISSING
        where = f" (tag {station.tag})" if station.tag is not None else ""
        self._hold(
            f"missing_{station.id}",
            f"{station.label}{where} not seen",
            f"Put the {station.label.lower()} in view of the overhead "
            "camera, then Resume",
            Step.SURVEY,
        )
        return True

    def _after_motion(self, step: Step, outcome: Outcome) -> None:
        last = outcome.last
        latency = last.duration_s if last else None
        if last is not None:
            self._strategies[step] = last.strategy.value
        if outcome.ok:
            self._finish_step(step, latency)
            if step is Step.PICK:
                self._enter(Step.CHECK_GRASP)
            elif step is Step.PLACE:
                self._placed()
                self._enter(Step.HOME)
            elif step is Step.HOME:
                self._enter(Step.LOG)
            return
        if step is Step.PICK:
            self._missed_grasp()
        elif step is Step.PLACE:
            label = self.target.label if self.target else "tray"
            self._hold(
                "place_failed",
                f"Could not place the block in the {label}",
                "Look at the overhead camera, clear the way, then Resume",
                Step.PLACE,
            )
        else:
            self._hold(
                "home_failed",
                "Could not reach Home",
                "Look at the overhead camera, clear the way, then Resume",
                Step.HOME,
            )

    def _missed_grasp(self) -> None:
        if self.view is None:
            return
        self.view.grasp_attempts += 1
        if self.view.grasp_attempts >= self.rules.max_grasp_attempts:
            self._hold(
                "no_grasp",
                f"Could not grasp after {self.view.grasp_attempts} tries",
                "Look at the overhead camera, move the block into the pick "
                "area, then Resume",
                Step.SURVEY,
            )
            self.view.grasp_attempts = 0
            self._run_market()
            return
        self._event(
            EventKind.STEP_FAILED,
            f"Missed grasp {self.view.grasp_attempts}, surveying again",
            step=Step.PICK,
        )
        self._enter(Step.SURVEY)

    def _do_check_grasp(self) -> None:
        holding = self._timed(Step.CHECK_GRASP, self.cell.holding_block)
        if holding:
            if self.view is not None:
                self.view.grasp_attempts += 1
            self._enter(Step.IDENTIFY)
            return
        self._missed_grasp()

    def _do_identify(self) -> None:
        brick = self._timed(Step.IDENTIFY, self.cell.identify)
        if brick is None and self.block is not None:
            brick = self.block.brick
        if self.view is not None:
            self.view.brick = brick
        self._enter(Step.INSPECT)

    def _do_inspect(self) -> None:
        brick = self.view.brick if self.view else None
        result: DefectResult = self._timed(
            Step.INSPECT, lambda: self.cell.inspect(brick)
        )
        self.result = result
        view = self._views[Step.INSPECT]
        view.device = result.device or None
        view.skill = result.model or None
        if result.latency_ms is not None:
            view.latency_ms = result.latency_ms
        if result.model and self.on_timing is not None:
            self.on_timing(
                result.model,
                result.device,
                result.precision,
                view.latency_ms or 0.0,
            )
        if self.view is not None:
            self.view.score = result.score
            self.view.threshold = result.threshold
            self.view.defect_type = result.defect_type
        self._enter(Step.DECIDE)

    def _do_decide(self) -> None:
        result = self.result
        self._finish_step(Step.DECIDE)
        if result is None:
            raise RuntimeError("no inspection result to decide on")
        if result.margin() < self.rules.unsure_band:
            if self._relooks < self.rules.relooks:
                self._relooks += 1
                self._event(
                    EventKind.VERDICT, "Unsure, looking again", step=Step.DECIDE
                )
                self._enter(Step.INSPECT)
                return
            self._enter(Step.ASK)
            return
        verdict = Verdict.GOOD if result.label == GOOD else Verdict.BAD
        self._event(
            EventKind.VERDICT,
            f"{verdict.value} ({result.score:.3f} vs {result.threshold:.3f})"
            + (f" [{result.views_text()}]" if result.views else ""),
            step=Step.DECIDE,
            strategy=Strategy.VISION,
        )
        self._route(verdict)

    def _do_ask(self) -> None:
        if self.question is not None:
            return
        self._asked = True
        if self.view is not None:
            self.view.verdict = Verdict.UNSURE
        if self.mode is Mode.AUTO:
            verdict = self.rules.auto_unsure
            self._event(
                EventKind.VERDICT,
                f"Unsure, sorted as {verdict.value} (auto rule)",
                step=Step.ASK,
            )
            self._finish_step(Step.ASK)
            self._route(verdict)
            return
        self.question = Question(
            id=f"cycle{self.cycle_index}",
            text="Is this block good or bad? Look at the inspect camera.",
            camera="inspect",
            answers=[Verdict.GOOD.value, Verdict.BAD.value],
        )
        self._event(EventKind.QUESTION, self.question.text, step=Step.ASK)

    def _route(self, verdict: Verdict) -> None:
        if self.step is Step.ASK:
            self._finish_step(Step.ASK)
        if self.view is not None:
            self.view.verdict = verdict
        target = self._target_for(verdict)
        self.target = target
        if self.view is not None:
            self.view.target_station = target.id if target else None
        if target is None or not target.seen:
            label = target.label if target else f"{verdict.value} tray"
            self._hold(
                f"missing_{verdict.value}",
                f"{label} not seen",
                f"Put the {label.lower()} in view of the overhead camera, "
                "then Resume",
                Step.PLACE,
            )
            return
        self._enter(Step.PLACE)

    def _target_for(self, verdict: Verdict) -> Station | None:
        if verdict is Verdict.GOOD:
            return self._by_role(StationRole.GOOD_TRAY)
        defect = self.result.defect_type if self.result else None
        if self.rules.route_defect_types and defect:
            for station in self.stations.values():
                if (
                    station.role is StationRole.DEFECT_TRAY
                    and station.defect_type == defect
                    and station.seen
                ):
                    return station
        return self._by_role(StationRole.BAD_TRAY)

    def _placed(self) -> None:
        if self.target is not None:
            self.target.count += 1
        verdict = self.view.verdict if self.view else None
        key = verdict.value if verdict else "unknown"
        self.counts[key] = self.counts.get(key, 0) + 1

    def _do_home(self) -> None:
        self._enter_motion(Step.HOME)

    def _do_log(self) -> None:
        self._finish_step(Step.LOG)
        if self.on_cycle is not None and self.view is not None:
            self.on_cycle(
                CycleRecord(
                    start_utc=self._cycle_started_utc,
                    end_utc=datetime.now(UTC),
                    cycle=self.cycle_index,
                    view=self.view,
                    asked=self._asked,
                    pick_strategy=self._strategies.get(Step.PICK, ""),
                    place_strategy=self._strategies.get(Step.PLACE, ""),
                    fallbacks=self._fallbacks,
                    duration_s=self.clock() - self._cycle_started,
                )
            )
        self._event(EventKind.RUN, f"Block {self.cycle_index} done")
        self._run_market()
        if self.mode is Mode.STEP:
            self._end_run("One cycle done")
            return
        self._new_cycle()

    # --- what the HMI draws -------------------------------------------

    def snapshot(self) -> Snapshot:
        steps = list(self._views.values())
        return Snapshot(
            time=self.clock(),
            run_state=self.run_state,
            mode=self.mode,
            cause=self.cause,
            cycle_index=self.cycle_index,
            step=self.step,
            stations=list(self.stations.values()),
            steps=steps,
            block=self.view,
            question=self.question,
            alarms=list(self.alarms.values()),
            events=list(self.events),
            counts=dict(self.counts),
            strategy_modes={
                step.value: self.supervisor.mode(step)
                for step in self.supervisor.chains
            },
            devices=list(self.devices),
            metrics=self.metrics,
            models=(
                self.registry.views(self.scoreboard) if self.registry else []
            ),
            market=self.market,
            tests=self._tests_view(),
            truth=self.truth.get() if self.truth else None,
        )


__all__ = [
    "OPERATOR_ID",
    "Cell",
    "CycleRecord",
    "Orchestrator",
    "Survey",
    "Truth",
    "log_cycle",
    "log_timing",
]
