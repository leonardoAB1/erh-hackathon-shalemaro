"""Station configuration, read from ``station.toml``.

One file says where everything is and how it is found: the stations and
their tags, the decision rules, step timeouts and strategy modes. The HMI,
the classical fallback and the camera focus all read it from here.
"""

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from shalemaro.contracts import (
    Locator,
    Station,
    StationRole,
    StrategyMode,
    Verdict,
)
from shalemaro.fsm import Step
from shalemaro.models import ModelSpec, Task, parse_models
from shalemaro.supervisor import DEFAULT_FALLBACK_AFTER, DEFAULT_TIMEOUT_S

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "station.toml"
OPERATOR_ID = "operator"
DEFAULT_UNSURE_BAND = 0.05
DEFAULT_RELOOKS = 1
DEFAULT_GRASP_ATTEMPTS = 3
DEFAULT_TAG_SIZE_M = 0.05

REQUIRED_ROLES = (
    StationRole.PICK_AREA,
    StationRole.GRIPPER,
    StationRole.INSPECT,
    StationRole.GOOD_TRAY,
    StationRole.BAD_TRAY,
    StationRole.HOME,
)


@dataclass
class Rules:
    unsure_band: float = DEFAULT_UNSURE_BAND
    """A score this close to the threshold is unsure."""
    relooks: int = DEFAULT_RELOOKS
    """Extra inspections of an unsure block before asking."""
    auto_unsure: Verdict = Verdict.BAD
    """In auto mode an unsure block is sorted as this, not asked."""
    max_grasp_attempts: int = DEFAULT_GRASP_ATTEMPTS
    route_defect_types: bool = True
    """Send a bad block to the tray of its defect type, if there is one."""


@dataclass
class CellConfig:
    stations: list[Station]
    rules: Rules = field(default_factory=Rules)
    timeouts_s: dict[Step, float] = field(default_factory=dict)
    strategy_modes: dict[Step, StrategyMode] = field(default_factory=dict)
    fallback_after: int = DEFAULT_FALLBACK_AFTER
    tag_family: str = "tag36h11"
    tag_size_m: float = DEFAULT_TAG_SIZE_M
    models: dict[Task, list[ModelSpec]] = field(default_factory=dict)
    """Candidate models per task (``[models.<task>]``)."""
    active_models: dict[Task, str] = field(default_factory=dict)
    raw: dict = field(default_factory=dict)
    """The whole file, for sections other modules own (models, poses,
    calibration)."""

    def timeout(self, step: Step) -> float:
        return self.timeouts_s.get(step, DEFAULT_TIMEOUT_S)


def operator_station() -> Station:
    return Station(
        id=OPERATOR_ID,
        role=StationRole.OPERATOR,
        label="Operator",
        locator=Locator.LIVE,
        camera="inspect",
    )


def parse(data: dict) -> CellConfig:
    stations = [
        Station(
            id=item["id"],
            role=StationRole(item["role"]),
            label=item["label"],
            locator=Locator(item["locator"]),
            camera=item["camera"],
            tag=item.get("tag"),
            defect_type=item.get("defect_type"),
        )
        for item in data.get("station", [])
    ]
    roles = {s.role for s in stations}
    missing = [r.value for r in REQUIRED_ROLES if r not in roles]
    if missing:
        raise ValueError(f"station.toml lacks stations: {missing}")
    tags = [s.tag for s in stations if s.tag is not None]
    if len(tags) != len(set(tags)):
        raise ValueError("station.toml: a tag is bound to two stations")
    if OPERATOR_ID not in {s.id for s in stations}:
        stations.append(operator_station())
    rules_data = dict(data.get("rules", {}))
    if "auto_unsure" in rules_data:
        rules_data["auto_unsure"] = Verdict(rules_data["auto_unsure"])
    cell = data.get("cell", {})
    models, active_models = parse_models(data)
    return CellConfig(
        stations=stations,
        rules=Rules(**rules_data),
        timeouts_s={
            Step(k): float(v) for k, v in data.get("timeouts_s", {}).items()
        },
        strategy_modes={
            Step(k): StrategyMode(v)
            for k, v in data.get("strategy", {}).items()
        },
        fallback_after=int(
            data.get("supervisor", {}).get(
                "fallback_after", DEFAULT_FALLBACK_AFTER
            )
        ),
        tag_family=cell.get("tag_family", "tag36h11"),
        tag_size_m=float(cell.get("tag_size_m", DEFAULT_TAG_SIZE_M)),
        models=models,
        active_models=active_models,
        raw=data,
    )


def load(path: Path = DEFAULT_CONFIG) -> CellConfig:
    with path.open("rb") as handle:
        return parse(tomllib.load(handle))
