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
CYCLE_SECTION = "cycle"
POSES_SECTION = "poses"
NEUTRAL_POSE = "neutral"
VLA_REST_POSE = "vla_rest"
POSES_FILE = "poses.toml"
"""Poses saved from the HMI, in the data folder (``bench.paths``)."""
POSE_DECIMALS = 2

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


DEFAULT_STALL_S_CLASSICAL = 3.0
DEFAULT_STALL_S_LEARNED = 6.0
"""Learned policies pause while Studio loads the next action chunk."""


@dataclass
class CellConfig:
    stations: list[Station]
    rules: Rules = field(default_factory=Rules)
    timeouts_s: dict[Step, float] = field(default_factory=dict)
    strategy_modes: dict[Step, StrategyMode] = field(default_factory=dict)
    fallback_after: int = DEFAULT_FALLBACK_AFTER
    stall_window_s_classical: float = DEFAULT_STALL_S_CLASSICAL
    stall_window_s_learned: float = DEFAULT_STALL_S_LEARNED
    """No joint motion this long is a stall (``[monitors]``)."""
    tag_family: str = "tag36h11"
    tag_size_m: float = DEFAULT_TAG_SIZE_M
    models: dict[Task, list[ModelSpec]] = field(default_factory=dict)
    """Candidate models per task (``[models.<task>]``)."""
    active_models: dict[Task, str] = field(default_factory=dict)
    home_pose: str = NEUTRAL_POSE
    """Where Home goes, and where every process starts from."""
    start_pose: str = NEUTRAL_POSE
    """A model's start pose when its candidate names none."""
    fallback_pose: str = VLA_REST_POSE
    """Used while a pose above is not taught yet."""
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
    cycle = data.get(CYCLE_SECTION, {})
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
        stall_window_s_classical=float(
            data.get("monitors", {}).get(
                "stall_window_s_classical", DEFAULT_STALL_S_CLASSICAL
            )
        ),
        stall_window_s_learned=float(
            data.get("monitors", {}).get(
                "stall_window_s_learned", DEFAULT_STALL_S_LEARNED
            )
        ),
        tag_family=cell.get("tag_family", "tag36h11"),
        tag_size_m=float(cell.get("tag_size_m", DEFAULT_TAG_SIZE_M)),
        models=models,
        active_models=active_models,
        home_pose=str(cycle.get("home_pose", NEUTRAL_POSE)),
        start_pose=str(cycle.get("start_pose", NEUTRAL_POSE)),
        fallback_pose=str(cycle.get("fallback_pose", VLA_REST_POSE)),
        raw=data,
    )


def poses_path() -> Path:
    """The saved-poses file: ``poses.toml`` in the data folder
    (SHALEMARO_DATA_DIR, ``~/shalemaro-data`` on the station)."""
    from shalemaro.bench.paths import data_dir

    return data_dir() / POSES_FILE


def read_poses(path: Path) -> dict[str, dict]:
    """The ``[poses.*]`` tables of a saved-poses file; empty if none."""
    if not path.is_file():
        return {}
    with path.open("rb") as handle:
        return dict(tomllib.load(handle).get(POSES_SECTION, {}))


def merge_poses(data: dict, saved: dict[str, dict]) -> dict:
    """``data`` with the saved poses over its own: a saved pose replaces
    the whole table, placeholder line included."""
    if saved:
        data[POSES_SECTION] = {**data.get(POSES_SECTION, {}), **saved}
    return data


def save_pose(path: Path, name: str, joints: dict[str, float]) -> None:
    """Write ``[poses.<name>]`` into the saved-poses file, keeping the
    other saved poses. ``joints`` are keyed ``<joint>.pos`` or plain."""
    if not name.isidentifier():
        raise ValueError(f"bad pose name {name!r}")
    poses = read_poses(path)
    poses[name] = {
        key.removesuffix(".pos"): round(float(value), POSE_DECIMALS)
        for key, value in joints.items()
    }
    lines = ["# Poses saved from the HMI; they override station.toml."]
    for pose, table in poses.items():
        lines += ["", f"[{POSES_SECTION}.{pose}]"]
        lines += [f"{key} = {float(value)!r}" for key, value in table.items()]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines) + "\n")


def load(
    path: Path = DEFAULT_CONFIG, poses_file: Path | None = None
) -> CellConfig:
    """``station.toml``, with the saved poses of ``poses_file`` over it
    when given (the HMI passes ``poses_path()``)."""
    with path.open("rb") as handle:
        data = tomllib.load(handle)
    if poses_file is not None:
        merge_poses(data, read_poses(poses_file))
    return parse(data)
