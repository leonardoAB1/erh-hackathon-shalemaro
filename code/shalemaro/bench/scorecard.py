"""Judging scorecard: KPIs turned into four scores out of 25 each.

One score per judging criterion (task success, Intel tech integration,
system efficiency, creativity and presentation). Each criterion is the mean
of its measured KPIs, each KPI scaled between a ``worst`` and a ``target``
value, times 25. A KPI without data is reported as not measured and does
not count, so a criterion with no data has no score rather than zero.

Targets are listed in ``documentation/architecture.md``; change them here
and there.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field

CRITERION_POINTS = 25.0
TOTAL_POINTS = 4 * CRITERION_POINTS

TASK = "task"
INTEL = "intel"
EFFICIENCY = "efficiency"
CREATIVITY = "creativity"
CRITERIA = (TASK, INTEL, EFFICIENCY, CREATIVITY)
CRITERION_TITLES = {
    TASK: "Task success",
    INTEL: "Intel tech",
    EFFICIENCY: "Efficiency",
    CREATIVITY: "Creativity",
}


@dataclass(frozen=True)
class Target:
    """One KPI: its criterion, unit, and the values for 0 and full marks.

    ``worst`` may be above ``target`` (lower is better) or below it.
    """

    key: str
    title: str
    criterion: str
    unit: str
    target: float
    worst: float


TARGETS: tuple[Target, ...] = (
    Target("success_pct", "Sort success", TASK, "%", 95.0, 50.0),
    Target("escape_pct", "Escape rate", TASK, "%", 0.0, 20.0),
    Target("overkill_pct", "Overkill rate", TASK, "%", 0.0, 30.0),
    Target("cycle_p50_s", "Cycle time p50", TASK, "s", 20.0, 60.0),
    Target("first_grasp_pct", "First-try grasp", TASK, "%", 90.0, 40.0),
    Target("type_acc_pct", "Defect type accuracy", TASK, "%", 90.0, 25.0),
    Target("accel_share_pct", "Models on GPU/NPU", INTEL, "%", 100.0, 0.0),
    Target("npu_busy_pct", "NPU in use", INTEL, "%", 20.0, 0.0),
    Target("openvino_share_pct", "Models on OpenVINO", INTEL, "%", 100.0, 0.0),
    Target(
        "detect_p50_ms", "Detector latency p50", EFFICIENCY, "ms", 30.0, 300.0
    ),
    Target("power_w", "Package power", EFFICIENCY, "W", 15.0, 45.0),
    Target(
        "energy_j_per_block", "Energy per block", EFFICIENCY, "J", 300.0, 1500.0
    ),
    Target(
        "thermal_headroom_c", "Thermal headroom", EFFICIENCY, "°C", 30.0, 0.0
    ),
    Target("throughput_bpm", "Throughput", CREATIVITY, "/min", 3.0, 0.5),
    Target("episodes", "Demonstrations recorded", CREATIVITY, "", 50.0, 0.0),
    Target("models_trained", "Models trained", CREATIVITY, "", 4.0, 0.0),
)


@dataclass
class KpiScore:
    key: str
    title: str
    unit: str
    value: float | None
    target: float
    points: float | None
    """Share of full marks, 0 to 1, or None when not measured."""


@dataclass
class CriterionScore:
    criterion: str
    title: str
    score: float | None
    """Out of ``CRITERION_POINTS``, or None when no KPI is measured."""
    kpis: list[KpiScore] = field(default_factory=list)


@dataclass
class Scorecard:
    criteria: list[CriterionScore]
    total: float | None
    """Sum over criteria with a score, out of ``TOTAL_POINTS``."""
    measured: int
    of: int


def scale(value: float, target: float, worst: float) -> float:
    """Value mapped to 0 (at or past ``worst``) .. 1 (at or past target)."""
    if target == worst:
        return 1.0
    share = (value - worst) / (target - worst)
    return min(1.0, max(0.0, share))


def score(
    values: Mapping[str, float | None],
    targets: tuple[Target, ...] = TARGETS,
) -> Scorecard:
    """Scorecard from KPI values keyed by ``Target.key``."""
    criteria: list[CriterionScore] = []
    measured = 0
    for criterion in CRITERIA:
        kpis: list[KpiScore] = []
        for target in targets:
            if target.criterion != criterion:
                continue
            value = values.get(target.key)
            points = (
                None
                if value is None
                else scale(value, target.target, target.worst)
            )
            kpis.append(
                KpiScore(
                    target.key,
                    target.title,
                    target.unit,
                    value,
                    target.target,
                    points,
                )
            )
        got = [kpi.points for kpi in kpis if kpi.points is not None]
        measured += len(got)
        result = sum(got) / len(got) * CRITERION_POINTS if got else None
        criteria.append(
            CriterionScore(criterion, CRITERION_TITLES[criterion], result, kpis)
        )
    scored = [c.score for c in criteria if c.score is not None]
    total = sum(scored) if scored else None
    return Scorecard(criteria, total, measured, len(targets))
