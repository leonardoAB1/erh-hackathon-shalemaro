"""States, modes, steps and commands of the sorting cell.

Two layers, ISA-88 style. The run layer is what the operator commands
(start, pause, stop). The cycle layer handles one block, step by step.
The software keeps the ISA-88 names; the screen shows the operator's word
from ``SCREEN_WORDS``.
"""

from enum import StrEnum


class RunState(StrEnum):
    IDLE = "idle"
    RUNNING = "running"
    HOLDING = "holding"
    HELD = "held"
    STOPPING = "stopping"
    STOPPED = "stopped"
    ABORTED = "aborted"
    FAULTED = "faulted"


class Mode(StrEnum):
    AUTO = "auto"
    """Cycles until the pick area is empty."""
    STEP = "step"
    """Runs one cycle, then returns to idle."""


class Step(StrEnum):
    SURVEY = "survey"
    PICK = "pick"
    CHECK_GRASP = "check_grasp"
    IDENTIFY = "identify"
    INSPECT = "inspect"
    DECIDE = "decide"
    ASK = "ask"
    PLACE = "place"
    HOME = "home"
    LOG = "log"


MOTION_STEPS = frozenset({Step.PICK, Step.PLACE, Step.HOME})
"""Steps that move the arm, run by the supervisor's strategy chains."""


class Command(StrEnum):
    START = "start"
    STEP = "step"
    PAUSE = "pause"
    RESUME = "resume"
    STOP = "stop"
    ESTOP = "estop"
    RESET = "reset"
    ACK = "ack"
    ANSWER = "answer"
    SET_STRATEGY = "set_strategy"
    SET_DEVICE = "set_device"
    SWAP_MODEL = "swap_model"
    BIND_TAG = "bind_tag"
    TAKE_OVER = "take_over"
    RUN_TEST = "run_test"
    RECALIBRATE = "recalibrate"
    INSTALL_CALIBRATION = "install_calibration"
    SET_TRUTH = "set_truth"
    SAVE_POSE = "save_pose"
    USE_BEST = "use_best"
    RESET_SCORES = "reset_scores"
    SET_MARKET = "set_market"
    SKIP_STEP = "skip_step"


ALLOWED: dict[Command, frozenset[RunState]] = {
    Command.START: frozenset({RunState.IDLE, RunState.STOPPED}),
    Command.STEP: frozenset({RunState.IDLE, RunState.STOPPED}),
    Command.PAUSE: frozenset({RunState.RUNNING}),
    Command.RESUME: frozenset({RunState.HELD}),
    Command.STOP: frozenset(
        {RunState.RUNNING, RunState.HOLDING, RunState.HELD}
    ),
    Command.ESTOP: frozenset(set(RunState) - {RunState.ABORTED}),
    Command.RESET: frozenset(
        {RunState.ABORTED, RunState.FAULTED, RunState.STOPPED}
    ),
    Command.ACK: frozenset(RunState),
    Command.ANSWER: frozenset({RunState.RUNNING}),
    Command.SET_STRATEGY: frozenset(
        {RunState.IDLE, RunState.STOPPED, RunState.HELD}
    ),
    Command.SET_DEVICE: frozenset({RunState.IDLE, RunState.STOPPED}),
    Command.SWAP_MODEL: frozenset(
        {RunState.IDLE, RunState.STOPPED, RunState.HELD}
    ),
    Command.BIND_TAG: frozenset({RunState.IDLE, RunState.STOPPED}),
    Command.TAKE_OVER: frozenset({RunState.RUNNING}),
    Command.RUN_TEST: frozenset({RunState.IDLE, RunState.STOPPED}),
    Command.RECALIBRATE: frozenset({RunState.IDLE, RunState.STOPPED}),
    Command.INSTALL_CALIBRATION: frozenset({RunState.IDLE, RunState.STOPPED}),
    Command.SET_TRUTH: frozenset(RunState),
    Command.SAVE_POSE: frozenset({RunState.IDLE, RunState.STOPPED}),
    Command.USE_BEST: frozenset(
        {RunState.IDLE, RunState.STOPPED, RunState.HELD}
    ),
    Command.RESET_SCORES: frozenset(
        {RunState.IDLE, RunState.STOPPED, RunState.HELD}
    ),
    Command.SET_MARKET: frozenset(RunState),
    Command.SKIP_STEP: frozenset({RunState.RUNNING, RunState.HELD}),
}
"""Run states in which each command is accepted."""

WHY_NOT: dict[Command, str] = {
    Command.START: "Only from Ready or Stopped",
    Command.STEP: "Only from Ready or Stopped",
    Command.PAUSE: "Only while running",
    Command.RESUME: "Only while paused",
    Command.STOP: "Nothing is running",
    Command.ESTOP: "Already stopped; press Reset",
    Command.RESET: "Only after an emergency stop, a fault or a stop",
    Command.ACK: "",
    Command.ANSWER: "No question is open",
    Command.SET_STRATEGY: "Pause or stop the run first",
    Command.SET_DEVICE: "Stop the run first",
    Command.SWAP_MODEL: "Pause or stop the run first",
    Command.BIND_TAG: "Stop the run first",
    Command.TAKE_OVER: "Only while a learned skill moves the arm",
    Command.RUN_TEST: "Stop the run first",
    Command.RECALIBRATE: "Stop the run first",
    Command.INSTALL_CALIBRATION: "Stop the run first",
    Command.SET_TRUTH: "",
    Command.SAVE_POSE: "Stop the run first",
    Command.USE_BEST: "Pause or stop the run first",
    Command.RESET_SCORES: "Pause or stop the run first",
    Command.SET_MARKET: "",
    Command.SKIP_STEP: "Only while running or paused",
}
"""Why a command is not available, shown next to the control."""

SCREEN_WORDS: dict[RunState, str] = {
    RunState.IDLE: "Ready",
    RunState.RUNNING: "Running",
    RunState.HOLDING: "Pausing",
    RunState.HELD: "Paused",
    RunState.STOPPING: "Stopping",
    RunState.STOPPED: "Stopped",
    RunState.ABORTED: "Emergency stop",
    RunState.FAULTED: "Fault",
}

STATE_ICONS: dict[RunState, str] = {
    RunState.IDLE: "circle",
    RunState.RUNNING: "play",
    RunState.HOLDING: "pause",
    RunState.HELD: "pause",
    RunState.STOPPING: "square",
    RunState.STOPPED: "square",
    RunState.ABORTED: "octagon-x",
    RunState.FAULTED: "triangle-alert",
}
"""Lucide icon names; always shown with the screen word."""

STEP_WORDS: dict[Step, str] = {
    Step.SURVEY: "Survey",
    Step.PICK: "Pick",
    Step.CHECK_GRASP: "Check grasp",
    Step.IDENTIFY: "Identify",
    Step.INSPECT: "Inspect",
    Step.DECIDE: "Decide",
    Step.ASK: "Ask",
    Step.PLACE: "Place",
    Step.HOME: "Home",
    Step.LOG: "Log",
}


def allowed(command: Command, state: RunState) -> bool:
    return state in ALLOWED[command]
