"""Laptop demo mode: a whole cell with no arm, cameras or models.

``build_fake`` gives an orchestrator on a ``FakeCell`` with skills that take
plausible times and sometimes fail, so fallbacks show; fake cameras; and
metrics whose hardware figures move while the cycle figures come from the
fake run's own logs.
"""

import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

from shalemaro.cell_tests import Candidate, RecalJob, TestError
from shalemaro.config import CellConfig
from shalemaro.contracts import (
    Block,
    CalibrationView,
    DeviceHealth,
    EpisodeView,
    FailReason,
    Health,
    Metrics,
    ModelMetric,
    Pose,
    RecalView,
    Strategy,
)
from shalemaro.detect.result import BAD, GOOD, DefectResult
from shalemaro.fsm import Step
from shalemaro.hmi.metrics import MetricsSource, finish
from shalemaro.hmi.truth import TruthFile, cycle_logger
from shalemaro.models import DEVICES, Kind, ModelSpec, Registry, Task
from shalemaro.orchestrator import Orchestrator, Survey, log_timing
from shalemaro.perception.cameras import Frame, Overlay
from shalemaro.skills import DONE, RUNNING, CycleContext, SkillStatus, failed

BRICKS = (
    "baby_blue_long",
    "blue_short",
    "green_long",
    "green_short",
    "pink_long",
    "red_long",
    "red_short",
    "yellow_short",
)
DEFECT_TYPES = ("missing_stud", "crack", "chip")
BLOCKS = 8
THRESHOLD = 0.5
GOOD_SHARE = 0.6
BAD_SHARE = 0.3
"""The rest of the blocks score close to the threshold: unsure."""
GOOD_SCORES = (0.05, 0.4)
BAD_SCORES = (0.6, 0.95)
UNSURE_HALF_WIDTH = 0.04
MISS_CHANCE = 0.1
"""Chance the gripper turns out empty after a pick."""
DETECT_MS = (18.0, 32.0)
PICK_AREA_HALF_M = 0.08
TRAY_POSES: tuple[tuple[float, float], ...] = (
    (0.25, -0.15),
    (0.25, 0.15),
    (0.15, 0.25),
    (0.15, -0.25),
)
"""World x, y of the trays in the order their tags appear in the config."""

PICK_TICKS = 50
PICK_IK_TICKS = 70
PLACE_TICKS = 40
PLACE_IK_TICKS = 50
HOME_TICKS = 30
"""At 20 ticks a second: 2.5 s, 3.5 s, 2 s, 2.5 s, 1.5 s."""
PICK_FAIL_CHANCE = 0.25
PLACE_FAIL_CHANCE = 0.1

POWER_W = (18.0, 32.0)
CPU_PCT = (15.0, 45.0)
GPU_PCT = (5.0, 60.0)
GPU_FREQ_MHZ = (900.0, 2000.0)
NPU_PCT = (0.0, 40.0)
MEM_GB = (9.0, 11.0)
CPU_TEMP_C = (55.0, 75.0)
WAVE_PERIOD_S = 20.0
FAKE_DETECTOR = "patchcore"
"""The fake inspect step takes no time; its detector timing stands in."""
FAKE_ESCAPE_RATE = 0.05
FAKE_OVERKILL_RATE = 0.1
FAKE_TYPE_ACCURACY = 0.7
"""Rates shown until the operator gives a truth on the fake run."""
FAKE_SOFTWARE = {"openvino": "fake", "devices": "CPU, GPU, NPU"}
FAKE_MODELS = (
    ModelMetric("act_pick", "GPU", "FP16", "3x480x640", 24.0, 23.0, 29.0, 1),
    ModelMetric("act_sort", "GPU", "FP16", "3x480x640", 22.0, 21.0, 27.0, 1),
    ModelMetric("identify", "CPU", "FP32", "3x224x224", 3.1, 3.0, 4.2, 1),
    ModelMetric("tags", "CPU", "FP32", "1x480x640", 6.5, 6.2, 8.0, 1),
    ModelMetric("act_pick", "CPU", "FP32", "3x480x640", 96.0, 94.0, 110.0, 1),
    ModelMetric("act_pick", "NPU", "INT8", "3x480x640", 31.0, 30.0, 36.0, 1),
    ModelMetric("act_sort", "CPU", "FP32", "3x480x640", 88.0, 86.0, 99.0, 1),
    ModelMetric("act_sort", "NPU", "INT8", "3x480x640", 29.0, 28.0, 33.0, 1),
)
"""Models the fake run does not time itself, the active device first, so
the HMI can compare devices offline."""
DETECT_SLOWDOWN = {"NPU": 1.0, "GPU": 1.3, "CPU": 3.5}
"""Fake detector latency per device, relative to the NPU."""


def survey_preview(config: CellConfig) -> Overlay:
    """Run the RGB survey on the fake overhead stream for HMI review."""
    from shalemaro.perception.intrinsics import load_intrinsics
    from shalemaro.perception.survey import analyse_frame, draw_overlay

    intrinsics = load_intrinsics(config)

    def overlay(frame: Frame) -> Frame:
        return draw_overlay(
            frame, analyse_frame(frame, None, intrinsics, config)
        )

    return overlay


@dataclass
class FakeCell:
    """A pick area with ``blocks`` blocks that empties as they are picked.

    When a survey finds the area empty a second time in a row, it refills,
    so pressing Start again shows a fresh run.
    """

    config: CellConfig
    blocks: int = BLOCKS
    rng: random.Random = field(default_factory=random.Random)
    _left: list[Block] = field(default_factory=list)
    _held: Block | None = None
    _empty_reported: bool = False
    stops: int = 0
    registry: Registry | None = None
    """Names the anomaly model and device in each result."""

    def __post_init__(self) -> None:
        self.refill()

    def refill(self) -> None:
        self._left = [self._block(n) for n in range(self.blocks)]
        self._empty_reported = False

    def _block(self, n: int) -> Block:
        x = self.rng.uniform(-PICK_AREA_HALF_M, PICK_AREA_HALF_M)
        y = self.rng.uniform(-PICK_AREA_HALF_M, PICK_AREA_HALF_M)
        yaw = self.rng.uniform(-math.pi, math.pi)
        return Block(
            f"b{n}", Pose("world", x, y, 0.0, yaw), self.rng.choice(BRICKS)
        )

    def survey(self) -> Survey:
        if not self._left:
            if self._empty_reported:
                self.refill()
            else:
                self._empty_reported = True
        tags = [s.tag for s in self.config.stations if s.tag is not None]
        poses = {
            tag: Pose("world", *TRAY_POSES[i % len(TRAY_POSES)], 0.0)
            for i, tag in enumerate(tags)
        }
        return Survey(poses, Pose("world", 0.0, 0.0, 0.0), list(self._left))

    def holding_block(self) -> bool:
        if not self._left or self.rng.random() < MISS_CHANCE:
            return False
        self._held = self._left.pop(0)
        return True

    def identify(self) -> str | None:
        return self._held.brick if self._held else None

    def inspect(self, brick: str | None) -> DefectResult:
        draw = self.rng.random()
        if draw < GOOD_SHARE:
            score = self.rng.uniform(*GOOD_SCORES)
        elif draw < GOOD_SHARE + BAD_SHARE:
            score = self.rng.uniform(*BAD_SCORES)
        else:
            score = THRESHOLD + self.rng.uniform(
                -UNSURE_HALF_WIDTH, UNSURE_HALF_WIDTH
            )
        bad = score >= THRESHOLD
        model, device = "patchcore", "NPU"
        if self.registry is not None:
            self.registry.get(Task.ANOMALY)
            spec = self.registry.active(Task.ANOMALY)
            model, device = spec.name, spec.device
        return DefectResult(
            BAD if bad else GOOD,
            score,
            THRESHOLD,
            brick=brick,
            defect_type=self.rng.choice(DEFECT_TYPES) if bad else None,
            model=model,
            device=device,
            precision="FP16",
            latency_ms=self.rng.uniform(*DETECT_MS)
            * DETECT_SLOWDOWN.get(device, 1.0),
        )

    def emergency_stop(self) -> None:
        self.stops += 1


@dataclass
class FlakySkill:
    """A skill that takes ``ticks`` polls and fails with ``fail_chance``."""

    name: str
    strategy: Strategy
    device: str
    ticks: int
    fail_chance: float = 0.0
    reason: FailReason = FailReason.NO_GRASP
    rng: random.Random = field(default_factory=random.Random)
    _left: int = 0
    _outcome: SkillStatus = DONE
    _running: bool = False

    def start(self, ctx: CycleContext) -> None:
        self._left = self.ticks
        self._running = True
        fails = self.rng.random() < self.fail_chance
        self._outcome = failed(self.reason) if fails else DONE

    def poll(self) -> SkillStatus:
        if not self._running:
            return failed(FailReason.CANCELLED)
        if self._left > 0:
            self._left -= 1
            return RUNNING
        self._running = False
        return self._outcome

    def cancel(self) -> None:
        self._running = False


def fake_skills(
    rng: random.Random,
) -> dict[Step, tuple[FlakySkill | None, FlakySkill | None]]:
    skill = partial(FlakySkill, rng=rng)
    return {
        Step.PICK: (
            skill(
                "act_pick",
                Strategy.LEARNED,
                "GPU",
                PICK_TICKS,
                PICK_FAIL_CHANCE,
                FailReason.NO_GRASP,
            ),
            skill("ik_pick", Strategy.IK, "CPU", PICK_IK_TICKS),
        ),
        Step.PLACE: (
            skill(
                "act_sort",
                Strategy.LEARNED,
                "GPU",
                PLACE_TICKS,
                PLACE_FAIL_CHANCE,
                FailReason.DIVERGING,
            ),
            skill("ik_place", Strategy.IK, "CPU", PLACE_IK_TICKS),
        ),
        Step.HOME: (None, skill("home", Strategy.TAUGHT, "CPU", HOME_TICKS)),
    }


@dataclass
class FakeDetector:
    """Stands in for an anomaly model; fusion runs on the CPU only."""

    name: str
    device: str
    cpu_only: bool = False

    def set_device(self, device: str) -> bool:
        if device not in DEVICES or (self.cpu_only and device != "CPU"):
            return False
        self.device = device
        return True


def _studio(spec: str, task: Task, device: str = "GPU") -> ModelSpec:
    return ModelSpec(task, spec, Kind.STUDIO, device)


def _ik(task: Task) -> ModelSpec:
    return ModelSpec(task, "ik", Kind.IK, "CPU")


def _classical(name: str, task: Task) -> ModelSpec:
    return ModelSpec(task, name, Kind.CLASSICAL, "CPU")


DEPTH_PICK = "depth-pick"
PLACE_BIN = "place-bin"


FAKE_CANDIDATES: dict[Task, list[ModelSpec]] = {
    Task.PICK: [
        _studio("act_pick", Task.PICK),
        _studio("smolvla_pick", Task.PICK, "NPU"),
        _ik(Task.PICK),
        _classical(DEPTH_PICK, Task.PICK),
    ],
    Task.PLACE_GOOD: [
        _studio("act_sort", Task.PLACE_GOOD),
        _ik(Task.PLACE_GOOD),
        _classical(PLACE_BIN, Task.PLACE_GOOD),
    ],
    Task.PLACE_BAD: [
        _studio("act_sort", Task.PLACE_BAD),
        _ik(Task.PLACE_BAD),
        _classical(PLACE_BIN, Task.PLACE_BAD),
    ],
    Task.PICK_FALLBACK: [
        _ik(Task.PICK_FALLBACK),
        _classical(DEPTH_PICK, Task.PICK_FALLBACK),
    ],
    Task.PLACE_FALLBACK: [
        _ik(Task.PLACE_FALLBACK),
        _classical(PLACE_BIN, Task.PLACE_FALLBACK),
    ],
    Task.ANOMALY: [
        ModelSpec(Task.ANOMALY, "patchcore", Kind.OPENVINO, "NPU"),
        ModelSpec(Task.ANOMALY, "anomalydino", Kind.OPENVINO, "GPU"),
        ModelSpec(Task.ANOMALY, "fusion", Kind.FUSION, "CPU"),
    ],
}


def fake_registry(rng: random.Random) -> Registry:
    """Fake candidates per task, so the HMI's model selectors work offline."""
    skill = partial(FlakySkill, rng=rng)

    def studio(spec: ModelSpec) -> FlakySkill:
        if spec.task is Task.PICK:
            return skill(
                spec.name,
                Strategy.LEARNED,
                spec.device,
                PICK_TICKS,
                PICK_FAIL_CHANCE,
                FailReason.NO_GRASP,
            )
        return skill(
            spec.name,
            Strategy.LEARNED,
            spec.device,
            PLACE_TICKS,
            PLACE_FAIL_CHANCE,
            FailReason.DIVERGING,
        )

    def detector(spec: ModelSpec) -> FakeDetector:
        return FakeDetector(spec.name, spec.device, spec.kind is Kind.FUSION)

    def classical(spec: ModelSpec) -> FlakySkill:
        if spec.name == DEPTH_PICK:
            return skill(spec.name, Strategy.VISION, "CPU", PICK_IK_TICKS)
        return skill(spec.name, Strategy.IK, "CPU", PLACE_IK_TICKS)

    return Registry(
        FAKE_CANDIDATES,
        {task: specs[0].name for task, specs in FAKE_CANDIDATES.items()},
        {
            Kind.STUDIO: studio,
            Kind.OPENVINO: detector,
            Kind.FUSION: detector,
            Kind.CLASSICAL: classical,
        },
    )


def _wave(span: tuple[float, float], t: float, phase: float) -> float:
    low, high = span
    angle = 2 * math.pi * t / WAVE_PERIOD_S + phase
    return low + (high - low) * (0.5 + 0.5 * math.sin(angle))


@dataclass
class FakeMetricsSource:
    """Hardware figures that move; cycle and model figures from the logs
    the fake run writes to ``folder``."""

    folder: Path
    clock: Callable[[], float] = time.monotonic
    detector_device: Callable[[], str] | None = None
    """The device the detector runs on now, to pick its timing."""

    def read(self) -> Metrics:
        metrics = MetricsSource(self.folder, with_software=False).read()
        t = self.clock()
        metrics.power_w = _wave(POWER_W, t, 0.0)
        metrics.cpu_pct = _wave(CPU_PCT, t, 1.0)
        metrics.gpu_pct = _wave(GPU_PCT, t, 2.0)
        metrics.gpu_freq_mhz = _wave(GPU_FREQ_MHZ, t, 2.0)
        metrics.npu_pct = _wave(NPU_PCT, t, 3.0)
        metrics.mem_used_gb = _wave(MEM_GB, t, 4.0)
        cpu_temp = _wave(CPU_TEMP_C, t, 5.0)
        metrics.temps_c = {"cpu_package": cpu_temp, "max": cpu_temp}
        if metrics.cycle_p50_s is not None:
            metrics.energy_per_block_j = metrics.power_w * metrics.cycle_p50_s
        metrics.models = list(FAKE_MODELS) + metrics.models
        metrics.software = dict(FAKE_SOFTWARE)
        device = self.detector_device() if self.detector_device else None
        timed = [m for m in metrics.models if m.model == FAKE_DETECTOR]
        detector = next(
            (m for m in timed if m.device == device),
            timed[0] if timed else None,
        )
        if detector is not None:
            metrics.detect_p50_ms = detector.p50_ms
        if metrics.trials == 0:
            metrics.escape_rate = FAKE_ESCAPE_RATE
            metrics.overkill_rate = FAKE_OVERKILL_RATE
            metrics.type_accuracy = FAKE_TYPE_ACCURACY
        finish(metrics)
        return metrics


def fake_devices() -> list[DeviceHealth]:
    return [
        DeviceHealth("arm", Health.OK, "fake"),
        DeviceHealth("studio", Health.OK, "fake"),
    ]


HOVER_TICKS = 100
GAP_M = (0.004, 0.015)
REACH_M = (0.002, 0.008)
FIT_STAGE_S = 1.0
FIT_PX = (1.6, 2.4)
FIT_FRAMES = 1800
FIT_EPISODES = 6


@dataclass
class HoverFake(FlakySkill):
    """The hover test's stand-in: reports a reach error and a tag gap."""

    reach_error_m: float | None = None
    tag_gap_m: float | None = None

    def start(self, ctx: CycleContext) -> None:
        super().start(ctx)
        self.reach_error_m = self.rng.uniform(*REACH_M)
        self.tag_gap_m = self.rng.uniform(*GAP_M)


@dataclass
class FakeBench:
    """The Tests panel offline: numbers that look like the real ones and
    a recalibration that takes a few seconds."""

    rng: random.Random = field(default_factory=random.Random)
    sleep: Callable[[float], None] = time.sleep
    view: CalibrationView = field(
        default_factory=lambda: CalibrationView(
            True, "gripper_tag", time.time(), 2.0, None
        )
    )
    job: RecalJob | None = None

    def __post_init__(self) -> None:
        self.job = RecalJob(self._fit)

    def calibration(self) -> CalibrationView:
        return self.view

    def tag_gap_m(self, joints: dict[str, float] | None = None) -> float:
        return self.rng.uniform(*GAP_M)

    def hover_skill(self) -> HoverFake:
        return HoverFake(
            "ik_hover", Strategy.IK, "CPU", HOVER_TICKS, rng=self.rng
        )

    def recalibration(self) -> RecalView:
        assert self.job is not None
        return self.job.view()

    def recalibrate(self) -> None:
        assert self.job is not None
        self.job.start()

    def _fit(self, progress: Callable[[str], None]) -> Candidate:
        for stage in ("Finding tags in fake-dataset", "Fitting"):
            progress(stage)
            self.sleep(FIT_STAGE_S)
        median = self.rng.uniform(*FIT_PX)
        episodes = [
            EpisodeView(e, 300, median + self.rng.uniform(0, 0.5), 3.0)
            for e in range(FIT_EPISODES)
        ]
        view = RecalView(
            dataset="fake-dataset",
            frames=FIT_FRAMES,
            median_px=median,
            p90_px=median * 2,
            episodes=episodes,
            base_shift_mm=self.rng.uniform(2, 12),
            base_turn_deg=self.rng.uniform(0.2, 2.0),
            detail=f"{FIT_EPISODES} episodes",
        )
        return Candidate(median, view)

    def install(self) -> str:
        assert self.job is not None
        candidate = self.job.candidate
        if candidate is None:
            raise TestError("Nothing to install: recalibrate first")
        self.view = CalibrationView(
            True, "gripper_tag", time.time(), float(candidate.calibration)
        )
        self.job.installed()
        return "Calibration installed (fake)"


def build_fake(
    config: CellConfig, folder: Path, seed: int | None = None
) -> tuple[Orchestrator, FakeCell, FakeMetricsSource]:
    """An orchestrator on a fake cell that logs to ``folder``."""
    rng = random.Random(seed)
    folder.mkdir(parents=True, exist_ok=True)
    registry = fake_registry(rng)
    cell = FakeCell(config, rng=rng, registry=registry)
    orchestrator = Orchestrator(
        config,
        cell,
        fake_skills(rng),
        on_cycle=cycle_logger(folder, config),
        on_timing=partial(log_timing, out_dir=folder),
        on_set_device=lambda model, device: device in DEVICES,
        registry=registry,
        bench=FakeBench(rng),
        truth=TruthFile(folder),
    )
    metrics = FakeMetricsSource(
        folder,
        detector_device=lambda: registry.active(Task.ANOMALY).device,
    )
    return orchestrator, cell, metrics
