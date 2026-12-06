"""Data shared by the orchestrator, the skills, perception and the HMI.

Everything here is plain dataclasses and string enums, so a snapshot turns
into JSON with ``to_jsonable`` and the HMI reads the same names the code
uses. Bump ``SCHEMA_VERSION`` on any change the HMI must follow.

Units: metres, radians, milliseconds, watts, joules, degrees Celsius.
"""

from dataclasses import dataclass, field, fields, is_dataclass
from enum import StrEnum
from typing import Any

from shalemaro.bench.scorecard import Scorecard
from shalemaro.fsm import Mode, RunState, Step

SCHEMA_VERSION = 1

WORLD = "world"
"""Global frame, set by the workspace AprilTags."""
BASE = "base"
"""Robot base frame."""


@dataclass(frozen=True)
class Pose:
    """A position and a heading in a named frame.

    Blocks and trays lie flat, so yaw about the frame's z axis is enough.
    Frames: ``world``, ``base``, ``cam_overhead``, ``cam_inspect``,
    ``gripper``, ``pick_area``, ``tray_<tag>``.
    """

    frame: str
    x: float
    y: float
    z: float
    yaw: float = 0.0


class StationRole(StrEnum):
    PICK_AREA = "pick_area"
    INPUT_TRAY = "input_tray"
    GRIPPER = "gripper"
    INSPECT = "inspect"
    GOOD_TRAY = "good_tray"
    BAD_TRAY = "bad_tray"
    DEFECT_TRAY = "defect_tray"
    HOME = "home"
    OPERATOR = "operator"


class Locator(StrEnum):
    """How a station is found."""

    SHAPE = "shape"
    """Fixed, found by its shape (the black square)."""
    TAG = "tag"
    """Movable, found by its AprilTag."""
    TAUGHT = "taught"
    """A taught arm pose."""
    LIVE = "live"
    """Follows the arm (the gripper)."""


ROLE_ICONS: dict[StationRole, str] = {
    StationRole.PICK_AREA: "square-dashed",
    StationRole.INPUT_TRAY: "inbox",
    StationRole.GRIPPER: "grab",
    StationRole.INSPECT: "scan-search",
    StationRole.GOOD_TRAY: "circle-check",
    StationRole.BAD_TRAY: "circle-x",
    StationRole.DEFECT_TRAY: "tag",
    StationRole.HOME: "house",
    StationRole.OPERATOR: "circle-help",
}
"""Lucide icon names; always shown with the station's word."""


class StationStatus(StrEnum):
    UPCOMING = "upcoming"
    ACTIVE = "active"
    DONE = "done"
    HELD = "held"
    SKIPPED = "skipped"
    MISSING = "missing"


@dataclass
class Station:
    id: str
    role: StationRole
    label: str
    locator: Locator
    camera: str
    """The camera that watches it: overhead, inspect or gripper."""
    tag: int | None = None
    defect_type: str | None = None
    """For a defect-type tray: the defect it collects."""
    pose: Pose | None = None
    seen: bool = False
    status: StationStatus = StationStatus.UPCOMING
    count: int = 0
    """Blocks left (pick area) or blocks placed (trays)."""

    @property
    def icon(self) -> str:
        return ROLE_ICONS[self.role]


class Strategy(StrEnum):
    LEARNED = "learned"
    IK = "ik"
    TAUGHT = "taught"
    VISION = "vision"
    OPERATOR = "operator"


STRATEGY_ICONS: dict[Strategy, str] = {
    Strategy.LEARNED: "brain-circuit",
    Strategy.IK: "axis-3d",
    Strategy.TAUGHT: "map-pin",
    Strategy.VISION: "eye",
    Strategy.OPERATOR: "user-round",
}


class StrategyMode(StrEnum):
    """Which skills of a motion step's chain may run."""

    AUTO = "auto"
    """Learned first, classical fallback."""
    LEARNED_ONLY = "learned_only"
    CLASSICAL_ONLY = "classical_only"


class FailReason(StrEnum):
    TIMEOUT = "timeout"
    STALL = "stall"
    NO_GRASP = "no_grasp"
    BLOCK_LOST = "block_lost"
    OUT_OF_REACH = "out_of_reach"
    DIVERGING = "diverging"
    POSE_ERROR = "pose_error"
    JOINT_LIMIT = "joint_limit"
    TAKE_OVER = "take_over"
    """The operator handed the step to the fallback."""
    NOT_SEEN = "not_seen"
    CANCELLED = "cancelled"
    ERROR = "error"


class Verdict(StrEnum):
    GOOD = "good"
    BAD = "bad"
    UNSURE = "unsure"


VERDICT_ICONS: dict[Verdict, str] = {
    Verdict.GOOD: "circle-check",
    Verdict.BAD: "circle-x",
    Verdict.UNSURE: "circle-help",
}


@dataclass(frozen=True)
class Block:
    """A block candidate found by the survey."""

    id: str
    pose: Pose
    brick: str | None = None
    """Brick type guessed from colour and size, if any."""
    in_demo_area: bool = True
    """False when it lies outside what the pick demos covered."""
    color: str | None = None
    """Overhead colour family, or unknown if the sample was rejected."""


@dataclass
class BlockView:
    """The block in the current cycle, as the HMI shows it."""

    index: int
    brick: str | None = None
    score: float | None = None
    threshold: float | None = None
    verdict: Verdict | None = None
    defect_type: str | None = None
    target_station: str | None = None
    grasp_attempts: int = 0


@dataclass
class StepView:
    step: Step
    station_id: str
    status: StationStatus = StationStatus.UPCOMING
    strategy: Strategy | None = None
    skill: str | None = None
    device: str | None = None
    latency_ms: float | None = None
    note: str = ""
    """For example the fallback reason: ``no_grasp``."""


class Priority(StrEnum):
    """ISA-18.2 priorities: 1 is the most urgent."""

    HIGH = "1"
    MEDIUM = "2"
    LOW = "3"


@dataclass
class Alarm:
    id: str
    priority: Priority
    text: str
    action: str
    """What the operator should do."""
    since: float
    active: bool = True
    acked: bool = False


class EventKind(StrEnum):
    RUN = "run"
    STEP_STARTED = "step_started"
    STEP_DONE = "step_done"
    STEP_FAILED = "step_failed"
    FALLBACK = "fallback"
    VERDICT = "verdict"
    QUESTION = "question"
    ALARM = "alarm"
    COMMAND = "command"


@dataclass
class Event:
    time: float
    kind: EventKind
    text: str
    step: Step | None = None
    strategy: Strategy | None = None
    reason: FailReason | None = None
    duration_ms: float | None = None


@dataclass
class Question:
    id: str
    text: str
    camera: str
    """The camera the operator should look at."""
    answers: list[str] = field(default_factory=list)


class Health(StrEnum):
    """NAMUR NE 107 status symbols."""

    OK = "ok"
    CHECK = "check"
    OUT_OF_SPEC = "out_of_spec"
    MAINTENANCE = "maintenance"
    FAILURE = "failure"


@dataclass
class DeviceHealth:
    name: str
    health: Health
    text: str = ""


@dataclass
class ModelMetric:
    """Latency of one model on one device. Always names device and
    precision (AGENTS.md)."""

    model: str
    device: str
    precision: str
    input_size: str
    last_ms: float | None = None
    p50_ms: float | None = None
    p95_ms: float | None = None
    count: int = 0


@dataclass
class ModelCandidate:
    """One model that can do a task (``shalemaro.models``)."""

    name: str
    kind: str
    """studio, openvino, fusion or ik (classical, no model)."""
    device: str


@dataclass
class ModelView:
    """The models of one task: which one is active, where, and loaded."""

    task: str
    active: str
    device: str
    kind: str
    loaded: bool
    candidates: list[ModelCandidate] = field(default_factory=list)
    error: str = ""
    """Why the active model could not be built, if it failed."""


@dataclass
class Metrics:
    power_w: float | None = None
    energy_per_block_j: float | None = None
    cpu_pct: float | None = None
    gpu_pct: float | None = None
    gpu_freq_mhz: float | None = None
    npu_pct: float | None = None
    mem_used_gb: float | None = None
    temps_c: dict[str, float] = field(default_factory=dict)
    cycle_p50_s: float | None = None
    cycle_p95_s: float | None = None
    blocks_per_min: float | None = None
    success_rate: float | None = None
    fallback_rate: dict[str, float] = field(default_factory=dict)
    """Share of motion attempts that fell back, per step."""
    models: list[ModelMetric] = field(default_factory=list)
    software: dict[str, str] = field(default_factory=dict)
    """Versions (OpenVINO, Anomalib, Studio) and available devices."""
    trials: int = 0
    """Blocks with a known truth behind the rates below."""
    escape_rate: float | None = None
    """Share of truly bad blocks the detector called good."""
    overkill_rate: float | None = None
    """Share of truly good blocks the detector called bad."""
    type_accuracy: float | None = None
    """Share of bad blocks with a known type whose type was named right."""
    first_grasp_rate: float | None = None
    """Share of recent cycles that held the block on the first grasp."""
    accel_share: float | None = None
    """Share of timed model runs on the GPU or the NPU."""
    openvino_share: float | None = None
    """Share of timed model runs with a precision, i.e. OpenVINO IR."""
    detect_p50_ms: float | None = None
    """Median time of the inspect step, detector included."""
    thermal_headroom_c: float | None = None
    """TjMax minus the CPU package temperature."""
    scorecard: Scorecard | None = None
    """The judging criteria scored from the figures above."""


@dataclass
class LastBlock:
    """The last finished block and the truth the operator gave for it."""

    cycle: int
    brick: str | None
    verdict: Verdict | None
    bowl: str | None
    """``good`` or ``bad``: the bowl it went to, None when in neither."""
    truth: str | None = None
    true_type: str | None = None


@dataclass
class CalibrationView:
    """The hand-eye calibration in use, for the Tests panel."""

    present: bool = False
    source: str = ""
    """gripper_tag or tape_corners."""
    created_unix: float = 0.0
    fit_median_px: float | None = None
    rms_mm: float | None = None


@dataclass
class TestResult:
    """The last test run from the HMI."""

    __test__ = False  # not a pytest class

    name: str
    ok: bool
    message: str
    time_unix: float
    duration_s: float | None = None
    reach_error_mm: float | None = None
    """Tip from FK of the reached joints against the target."""
    tag_gap_mm: float | None = None
    """Gripper tag seen by the overhead camera against FK and the
    calibration."""


@dataclass
class EpisodeView:
    episode: int
    frames: int
    held_out_median_px: float
    base_shift_mm: float


@dataclass
class RecalView:
    """The hand-eye fit started from the HMI, and its candidate."""

    stage: str = "idle"
    """idle, running, done or failed."""
    detail: str = ""
    dataset: str = ""
    frames: int = 0
    median_px: float | None = None
    p90_px: float | None = None
    episodes: list[EpisodeView] = field(default_factory=list)
    base_shift_mm: float | None = None
    """How far the candidate moves the base against the calibration in
    use."""
    base_turn_deg: float | None = None
    installable: bool = False


@dataclass
class TestsView:
    __test__ = False  # not a pytest class

    calibration: CalibrationView = field(default_factory=CalibrationView)
    last: TestResult | None = None
    recal: RecalView = field(default_factory=RecalView)
    running: str = ""
    """The test that moves the arm now, empty when none."""
    available: bool = False
    """False when the station offers no tests (no bench)."""


@dataclass
class Snapshot:
    """Everything the HMI draws, sent about 10 times a second."""

    time: float
    run_state: RunState
    mode: Mode
    cause: str
    """Why the run is held, faulted or stopped; empty otherwise."""
    cycle_index: int
    step: Step | None
    stations: list[Station]
    steps: list[StepView]
    block: BlockView | None
    question: Question | None
    alarms: list[Alarm]
    events: list[Event]
    counts: dict[str, int]
    strategy_modes: dict[str, StrategyMode]
    devices: list[DeviceHealth] = field(default_factory=list)
    metrics: Metrics | None = None
    models: list[ModelView] = field(default_factory=list)
    tests: TestsView = field(default_factory=TestsView)
    last_block: LastBlock | None = None
    """The last finished block, for the operator to give its truth."""
    version: int = SCHEMA_VERSION


def to_jsonable(value: Any) -> Any:
    """Dataclasses and enums to plain JSON types, recursively."""
    if is_dataclass(value) and not isinstance(value, type):
        data = {f.name: getattr(value, f.name) for f in fields(value)}
        if isinstance(value, Station):
            data["icon"] = value.icon
        return to_jsonable(data)
    if isinstance(value, StrEnum):
        return value.value
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [to_jsonable(v) for v in value]
    return value
