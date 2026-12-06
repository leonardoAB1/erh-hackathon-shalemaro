import time
import tomllib
from pathlib import Path

import numpy as np
import pytest

from shalemaro.config import DEFAULT_CONFIG, load
from shalemaro.contracts import (
    BASE,
    Block,
    FailReason,
    Locator,
    Pose,
    Station,
    StationRole,
    Strategy,
)
from shalemaro.fsm import RunState, Step
from shalemaro.models import Kind, ModelError, ModelSpec, Registry, Task
from shalemaro.orchestrator import Orchestrator
from shalemaro.policy.arm import JOINTS
from shalemaro.policy.classical_skills import (
    CLEAR_VIEW,
    DepthPickSkill,
    DriverUnits,
    PlaceBinSkill,
    brick_color,
    classical_skill,
)
from shalemaro.policy.fake_arm import FakeArm
from shalemaro.policy.joints import GripperSettings
from shalemaro.skills import (
    GRASPED,
    CycleContext,
    FakeSkill,
    SkillState,
    SkillStatus,
)
from tests.test_orchestrator import Clock, FakeCell

GRIPPER = "gripper.pos"
TICK_S = 0.05
PLAN_TIMEOUT_S = 10.0
START_BUDGET_S = 0.02
MAX_POLLS = 20_000
HOME_DEG = [0.0, -40.0, 40.0, 60.0, 0.0, 0.0]
INSPECT = {
    "shoulder_pan.pos": 0.0,
    "shoulder_lift.pos": -20.0,
    "elbow_flex.pos": 20.0,
    "wrist_flex.pos": 0.0,
    "wrist_roll.pos": 0.0,
    "gripper.pos": 30.0,
}
BRICK_PIXEL = (200.0, 200.0)


class SkillClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        self.now += TICK_S
        return self.now


def arm_config() -> dict:
    return tomllib.loads(DEFAULT_CONFIG.read_text())["arm"]


@pytest.fixture(scope="module")
def units() -> DriverUnits:
    return DriverUnits.from_config(arm_config())


def drive(skill, labels: list[str] | None = None) -> SkillStatus:  # noqa: ANN001
    for _ in range(MAX_POLLS):
        if skill.phase == "planning":
            skill.wait_planned(PLAN_TIMEOUT_S)
        status = skill.poll()
        if labels is not None and skill.motion.label not in labels[-1:]:
            labels.append(skill.motion.label)
        if status.state is not SkillState.RUNNING:
            return status
    raise AssertionError("skill never finished")


# --- units -----------------------------------------------------------------


def test_driver_units_round_trip(units: DriverUnits) -> None:
    joints = {j: 10.0 * i for i, j in enumerate(JOINTS)}
    q = units.to_driver(joints)
    back = units.to_station(q)
    for name in JOINTS[:-1]:
        assert back[name] == pytest.approx(joints[name])
    assert q[-1] == joints[GRIPPER]


def test_normalized_unit_is_span_over_200_ticks(units: DriverUnits) -> None:
    pan = arm_config()["joints"]["shoulder_pan"]
    span = pan["range_max"] - pan["range_min"]
    joints = dict.fromkeys(JOINTS, 0.0) | {"shoulder_pan.pos": 100.0}
    expected = span / 2 * 360 / 4096
    assert units.to_driver(joints)[0] == pytest.approx(expected)


def test_degrees_unit_is_identity() -> None:
    units = DriverUnits.from_config(arm_config() | {"unit": "degrees"})
    q = [12.0, -30.0, 40.0, 5.0, 90.0]
    targets = units.to_station(q)
    assert list(targets.values()) == pytest.approx(q)


def test_brick_color_from_brick_type() -> None:
    assert brick_color("red_short") == "red"
    assert brick_color("weird_long") is None
    assert brick_color(None) is None


# --- depth pick ---------------------------------------------------------------


def pick_map(path: Path, home: bool = True) -> Path:
    from shalemaro.classical.pick_map import PickMap, Sample

    pm = PickMap()
    for u in (100.0, 300.0):
        for v in (100.0, 300.0):
            grasp = [u / 10, -20.0, 30.0, 60.0, 0.0, 0.0]
            hover = [u / 10, -30.0, 20.0, 60.0, 0.0, 0.0]
            pm.samples.append(Sample((u, v), 0.0, grasp, hover))
    if home:
        pm.poses["home"] = HOME_DEG
    file = path / "pick_map.json"
    pm.save(file)
    return file


def bricks(color: str = "red", pixel=BRICK_PIXEL) -> list:  # noqa: ANN001
    from shalemaro.classical.detect import Brick

    return [Brick(color, pixel, 0.0, (40.0, 20.0), 20.0, 800)]


def frame() -> tuple[np.ndarray, np.ndarray]:
    return np.zeros((4, 4, 3), np.uint8), np.zeros((4, 4), np.uint16)


def depth_pick(
    tmp_path: Path,
    units: DriverUnits,
    arm: FakeArm,
    found: list | None = None,
    home: bool = True,
) -> tuple[DepthPickSkill, list]:
    frames: list = []

    def grab() -> tuple[np.ndarray, np.ndarray]:
        # The arm must be home (out of view) when the camera looks.
        frames.append(dict(arm.joints))
        return frame()

    skill = DepthPickSkill(
        arm,
        units,
        INSPECT,
        GripperSettings(),
        pick_map(tmp_path, home),
        frames=grab,
        detect=lambda rgb, depth: bricks() if found is None else found,
        clock=SkillClock(),
    )
    return skill, frames


def pick_ctx(brick: str | None = "red_short") -> CycleContext:
    return CycleContext(Step.PICK, Block("b1", Pose(BASE, 0, 0, 0), brick))


def test_depth_pick_goes_home_then_picks_and_inspects(
    tmp_path: Path, units: DriverUnits
) -> None:
    arm = FakeArm()
    skill, frames = depth_pick(tmp_path, units, arm)
    began = time.perf_counter()
    skill.start(pick_ctx())
    assert time.perf_counter() - began < START_BUDGET_S
    labels: list[str] = []
    status = drive(skill, labels)
    assert status.state is SkillState.DONE, status
    assert labels[:1] == [CLEAR_VIEW]
    assert labels[-5:] == ["open", "descend", "close", "lift", "inspect"]
    home = units.to_station(HOME_DEG)
    assert len(frames) == 1
    for name, value in home.items():
        assert frames[0][name] == pytest.approx(value, abs=3.0)
    assert arm.holding
    assert arm.joints["shoulder_lift.pos"] == pytest.approx(-20.0, abs=3.0)


def test_depth_pick_from_home_looks_at_once(
    tmp_path: Path, units: DriverUnits
) -> None:
    home = units.to_station(HOME_DEG)
    arm = FakeArm(joints={**home, GRIPPER: 0.0})
    skill, frames = depth_pick(tmp_path, units, arm)
    skill.start(pick_ctx())
    labels: list[str] = []
    assert drive(skill, labels).state is SkillState.DONE
    assert CLEAR_VIEW not in labels
    assert len(frames) == 1


def test_depth_pick_without_home_pose_looks_at_once(
    tmp_path: Path, units: DriverUnits
) -> None:
    skill, frames = depth_pick(tmp_path, units, FakeArm(), home=False)
    skill.start(pick_ctx(None))
    assert drive(skill).state is SkillState.DONE
    assert len(frames) == 1


def test_depth_pick_reports_a_missed_grasp(
    tmp_path: Path, units: DriverUnits
) -> None:
    skill, _ = depth_pick(tmp_path, units, FakeArm(block_present=False))
    skill.start(pick_ctx())
    status = drive(skill)
    assert status.reason is FailReason.NO_GRASP


def test_depth_pick_with_no_brick_in_the_area(
    tmp_path: Path, units: DriverUnits
) -> None:
    outside = bricks(pixel=(900.0, 900.0))
    skill, _ = depth_pick(tmp_path, units, FakeArm(), found=outside)
    skill.start(pick_ctx())
    status = drive(skill)
    assert status.reason is FailReason.NOT_SEEN


def test_depth_pick_takes_any_colour_when_none_matches(
    tmp_path: Path, units: DriverUnits
) -> None:
    skill, _ = depth_pick(tmp_path, units, FakeArm(), found=bricks("blue"))
    skill.start(pick_ctx("red_short"))
    assert drive(skill).state is SkillState.DONE


def test_depth_pick_without_a_map_says_how_to_teach(
    tmp_path: Path, units: DriverUnits
) -> None:
    skill = DepthPickSkill(
        FakeArm(), units, map_path=tmp_path / "none.json", frames=frame
    )
    skill.start(pick_ctx())
    status = drive(skill)
    assert status.reason is FailReason.ERROR
    assert "teach" in status.detail


def test_depth_pick_takeover_with_the_block_held(
    tmp_path: Path, units: DriverUnits
) -> None:
    arm = FakeArm(holding=True)
    arm.joints[GRIPPER] = arm.held
    skill, frames = depth_pick(tmp_path, units, arm)
    ctx = pick_ctx()
    ctx.extras[GRASPED] = True
    skill.start(ctx)
    labels: list[str] = []
    assert drive(skill, labels).state is SkillState.DONE
    assert labels == ["close", "home", "inspect"]
    assert frames == []


LOW_TIP = np.array([0.22, 0.0, 0.02])
"""A tip 2 cm over the table, under the home pose's 8 cm."""


def low_arm(units: DriverUnits, held: bool) -> FakeArm:
    """The jaws low over the table, in Sasank's convention (URDF radians
    are driver degrees)."""
    from shalemaro.policy.kinematics import Kinematics

    sol = Kinematics().solve_top_down(LOW_TIP, 0.0, np.zeros(5), 0.15)
    assert sol is not None
    joints = units.to_station(np.degrees(sol.q))
    arm = FakeArm(joints={**joints, GRIPPER: 0.0}, holding=held)
    if held:
        arm.joints[GRIPPER] = arm.targets[GRIPPER] = arm.held
    return arm


def tip_height(units: DriverUnits, joints: dict) -> float:
    from shalemaro.policy.kinematics import Kinematics

    q = np.radians(units.to_driver(joints)[:5])
    return float(Kinematics().fk(q)[2, 3])


def track_heights(arm: FakeArm, units: DriverUnits) -> list[tuple]:
    """Records (tip height, tip x, y) at every read of the fake arm."""
    from shalemaro.policy.kinematics import Kinematics

    kin = Kinematics()
    seen: list[tuple] = []
    read = arm.read_joints

    def reading() -> dict:
        joints = read()
        q = np.radians(units.to_driver(joints)[:5])
        seen.append(tuple(kin.fk(q)[:3, 3]))
        return joints

    arm.read_joints = reading
    return seen


@pytest.mark.parametrize("held", [True, False])
def test_depth_pick_rises_before_going_home_from_low(
    tmp_path: Path, units: DriverUnits, held: bool
) -> None:
    arm = low_arm(units, held)
    assert tip_height(units, arm.joints) < 0.03
    skill, frames = depth_pick(tmp_path, units, arm)
    ctx = pick_ctx()
    if held:
        ctx.extras[GRASPED] = True
    seen = track_heights(arm, units)
    skill.start(ctx)
    labels: list[str] = []
    assert drive(skill, labels).state is SkillState.DONE
    expected = ["close", "clear", "home"] if held else ["clear", CLEAR_VIEW]
    assert labels[: len(expected)] == expected
    # Straight up first: no sideways move while the tip is low.
    for x, y, z in seen:
        if z < 0.06:
            assert np.hypot(x - LOW_TIP[0], y - LOW_TIP[1]) < 0.02


def test_depth_pick_cancel_holds_the_arm(
    tmp_path: Path, units: DriverUnits
) -> None:
    arm = FakeArm()
    skill, _ = depth_pick(tmp_path, units, arm)
    skill.start(pick_ctx())
    skill.wait_planned(PLAN_TIMEOUT_S)
    skill.poll()
    skill.cancel()
    assert arm.holds == 1
    assert skill.poll().reason is FailReason.CANCELLED
    skill.cancel()  # safe twice, and with nothing running


# --- place bin ----------------------------------------------------------------

SPOTS = {
    "good": np.array([0.2, 0.1, 0.01]),
    "bad": np.array([0.2, -0.1, 0.01]),
    "pick": np.array([0.25, 0.0, 0.0]),
}
LIFT = [0.0, -10.0, 10.0, 50.0, 0.0]
OVER = [20.0, -5.0, 5.0, 50.0, 0.0]
DROP = [20.0, 5.0, 5.0, 50.0, 0.0]
HOME = [0.0, -30.0, 30.0, 60.0, 0.0]
REST_TOL = 0.5
"""Station units: place_bin's rest pose against [poses.home]."""


def old_planner(kin, q_deg, spots, bin_name):  # noqa: ANN001, ANN201
    """``place_bin.plan`` before #138: lift, above, drop."""
    sign = 1 if bin_name == "good" else -1
    over = [sign * OVER[0], *OVER[1:]]
    drop = [sign * DROP[0], *DROP[1:]]
    return [("lift", LIFT), ("above", over), ("drop", drop)]


def new_planner(kin, q_deg, spots, bin_name):  # noqa: ANN001, ANN201
    """``place_bin.plan`` with #138: also up and home."""
    path = old_planner(kin, q_deg, spots, bin_name)
    return [*path, ("up", path[1][1]), ("home", HOME)]


def tray(role: StationRole) -> Station:
    return Station("t", role, "tray", Locator.TAG, "overhead", tag=1)


def place(units: DriverUnits, arm: FakeArm, planner=old_planner):  # noqa: ANN001, ANN201
    return PlaceBinSkill(
        arm,
        units,
        GripperSettings(),
        spots=lambda: dict(SPOTS),
        planner=planner,
        kinematics=object(),
        clock=SkillClock(),
    )


def held_arm() -> FakeArm:
    arm = FakeArm(holding=True)
    arm.joints[GRIPPER] = arm.held
    arm.targets[GRIPPER] = arm.held
    return arm


@pytest.mark.parametrize(
    ("planner", "tail"),
    [(old_planner, ["up"]), (new_planner, ["up", "home"])],
)
def test_place_bin_squeezes_drops_and_goes_up(
    units: DriverUnits,
    planner,
    tail: list[str],  # noqa: ANN001
) -> None:
    arm = held_arm()
    skill = place(units, arm, planner)
    skill.start(CycleContext(Step.PLACE, station=tray(StationRole.BAD_TRAY)))
    labels: list[str] = []
    status = drive(skill, labels)
    assert status.state is SkillState.DONE, status
    assert labels == ["squeeze", "lift", "above", "drop", "open", *tail]
    assert not arm.holding
    assert arm.joints[GRIPPER] == pytest.approx(GripperSettings().open)
    end = units.to_station(HOME if tail[-1] == "home" else OVER)
    if tail[-1] == "up":
        end = units.to_station([-OVER[0], *OVER[1:]])
    for name, value in end.items():
        assert arm.joints[name] == pytest.approx(value, abs=3.0)


def test_place_bin_ends_at_the_rest_pose_with_closed_jaws(
    units: DriverUnits,
) -> None:
    def rest_planner(*args):  # noqa: ANN002, ANN202
        return [*new_planner(*args), ("roll", HOME), ("rest", HOME)]

    arm = held_arm()
    skill = place(units, arm, rest_planner)
    skill.start(CycleContext(Step.PLACE, station=tray(StationRole.BAD_TRAY)))
    labels: list[str] = []
    assert drive(skill, labels).state is SkillState.DONE
    assert labels[-4:] == ["up", "home", "roll", "rest"]
    assert arm.targets[GRIPPER] == pytest.approx(GripperSettings().close)


def test_place_bin_rest_ends_exactly_at_the_vla_rest_pose(
    units: DriverUnits,
) -> None:
    from shalemaro.policy.joints import load_pose

    home = load_pose(tomllib.loads(DEFAULT_CONFIG.read_text()), "vla_rest")

    def rest_planner(*args):  # noqa: ANN002, ANN202
        return [*new_planner(*args), ("roll", HOME), ("rest", HOME)]

    arm = held_arm()
    skill = PlaceBinSkill(
        arm,
        units,
        GripperSettings(),
        spots=lambda: dict(SPOTS),
        planner=rest_planner,
        kinematics=object(),
        clock=SkillClock(),
        home=home,
    )
    skill.start(CycleContext(Step.PLACE, station=tray(StationRole.BAD_TRAY)))
    assert drive(skill).state is SkillState.DONE
    for joint, value in home.items():
        if joint != GRIPPER:
            assert arm.targets[joint] == pytest.approx(value, abs=REST_TOL)


def test_place_bin_rest_constant_is_the_vla_rest_pose(
    units: DriverUnits,
) -> None:
    """The standalone script's rest pose, read without importing its cv2."""
    import ast

    from shalemaro.policy.joints import load_pose

    source = Path(__file__).parents[1] / "shalemaro/policy/place_bin.py"
    rest = next(
        ast.literal_eval(node.value.args[0])
        for node in ast.walk(ast.parse(source.read_text()))
        if isinstance(node, ast.Assign)
        and getattr(node.targets[0], "id", "") == "VLA_REST_DEG"
    )
    home = load_pose(tomllib.loads(DEFAULT_CONFIG.read_text()), "vla_rest")
    for joint, value in units.to_station(rest[:5]).items():
        assert value == pytest.approx(home[joint], abs=REST_TOL)


def test_place_bin_with_empty_jaws_fails_before_moving(
    units: DriverUnits,
) -> None:
    arm = FakeArm()
    skill = place(units, arm)
    skill.start(CycleContext(Step.PLACE, station=tray(StationRole.GOOD_TRAY)))
    labels: list[str] = []
    status = drive(skill, labels)
    assert status.reason is FailReason.BLOCK_LOST
    assert labels == ["squeeze"]


def test_place_bin_needs_a_saved_plate(units: DriverUnits) -> None:
    skill = PlaceBinSkill(
        held_arm(), units, spots=lambda: {}, planner=old_planner
    )
    skill.start(CycleContext(Step.PLACE, station=tray(StationRole.GOOD_TRAY)))
    assert drive(skill).reason is FailReason.NOT_SEEN


def test_place_bin_unreachable_plate(units: DriverUnits) -> None:
    def unreachable(*_args):  # noqa: ANN002, ANN202
        raise RuntimeError("IK: above unreachable")

    skill = place(units, held_arm(), unreachable)
    skill.start(CycleContext(Step.PLACE, station=tray(StationRole.GOOD_TRAY)))
    status = drive(skill)
    assert status.reason is FailReason.OUT_OF_REACH
    assert "unreachable" in status.detail


def test_place_bin_plans_with_sasanks_place_bin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, units: DriverUnits
) -> None:
    """The real ``place_bin`` (either version), from saved plates."""
    pytest.importorskip("cv2")
    import json

    from shalemaro.policy import classical_skills, place_bin

    new = hasattr(place_bin, "load_spots")
    file = tmp_path / "spots.json"
    saved = (
        {k: v.tolist() for k, v in SPOTS.items()}
        if new
        else {"1": SPOTS["good"].tolist(), "2": SPOTS["bad"].tolist()}
    )
    file.write_text(json.dumps(saved))
    monkeypatch.setattr(place_bin, "SPOTS_FILE" if new else "PLATES_FILE", file)
    spots = classical_skills.saved_spots()
    assert set(spots) >= {"good", "bad"}
    rest = {j: 0.0 for j in JOINTS} | {
        "shoulder_lift.pos": -50.0,
        "elbow_flex.pos": 50.0,
        "wrist_flex.pos": 50.0,
    }
    skill = PlaceBinSkill(held_arm(), units, spots=lambda: spots)
    plan = skill.plan(
        CycleContext(Step.PLACE, station=tray(StationRole.GOOD_TRAY)), rest
    )
    labels = [w.label for w in plan]
    assert labels[:5] == ["squeeze", "lift", "above", "drop", "open"]
    assert labels[5] == "up"


# --- factory and registry -----------------------------------------------------


def test_classical_skill_by_name_or_alias() -> None:
    config = arm_config()
    arm = FakeArm()
    assert isinstance(
        classical_skill("depth-pick", arm, config, INSPECT), DepthPickSkill
    )
    assert isinstance(classical_skill("place_bin", arm, config), PlaceBinSkill)
    with pytest.raises(ValueError, match="no classical skill"):
        classical_skill("teleport", arm, config)


def test_station_toml_offers_the_classical_skills() -> None:
    config = load()

    def names(task: Task, kind: Kind) -> set[str]:
        return {s.name for s in config.models[task] if s.kind is kind}

    assert names(Task.PICK, Kind.CLASSICAL) == {"depth-pick"}
    assert names(Task.PICK_FALLBACK, Kind.CLASSICAL) == {"depth-pick"}
    for task in (Task.PLACE_GOOD, Task.PLACE_BAD, Task.PLACE_FALLBACK):
        assert names(task, Kind.CLASSICAL) == {"place-bin"}
    for specs in config.models.values():
        for spec in specs:
            if spec.kind is Kind.CLASSICAL:
                assert spec.device == "CPU"


def classical_registry(built: dict[str, FakeSkill]) -> Registry:
    def studio(spec: ModelSpec) -> FakeSkill:
        return built.setdefault(
            spec.name, FakeSkill(spec.name, Strategy.LEARNED, "GPU", ticks=2)
        )

    def classical(spec: ModelSpec) -> FakeSkill:
        key = f"{spec.task}:{spec.name}"
        return built.setdefault(
            key, FakeSkill(spec.name, Strategy.VISION, ticks=2)
        )

    def spec(task: Task, name: str, kind: Kind) -> ModelSpec:
        return ModelSpec(task, name, kind, "CPU")

    candidates = {
        Task.PICK: [
            ModelSpec(Task.PICK, "act", Kind.STUDIO, "GPU"),
            spec(Task.PICK, "ik", Kind.IK),
            spec(Task.PICK, "depth-pick", Kind.CLASSICAL),
        ],
        Task.PICK_FALLBACK: [
            spec(Task.PICK_FALLBACK, "ik", Kind.IK),
            spec(Task.PICK_FALLBACK, "depth-pick", Kind.CLASSICAL),
        ],
    }
    return Registry(
        candidates,
        {Task.PICK: "act", Task.PICK_FALLBACK: "ik"},
        {Kind.STUDIO: studio, Kind.CLASSICAL: classical},
    )


def classical_rig() -> tuple[Orchestrator, FakeSkill, dict[str, FakeSkill]]:
    built: dict[str, FakeSkill] = {}
    pick_ik = FakeSkill("ik_pick", Strategy.IK, ticks=2)
    orch = Orchestrator(
        load(),
        FakeCell(),
        {
            Step.PICK: (None, pick_ik),
            Step.PLACE: (None, FakeSkill("ik_place", Strategy.IK)),
            Step.HOME: (None, FakeSkill("home", Strategy.TAUGHT)),
        },
        clock=Clock(),
        registry=classical_registry(built),
    )
    return orch, pick_ik, built


def run_until(orch: Orchestrator, done, ticks: int = 500) -> None:  # noqa: ANN001
    for _ in range(ticks):
        if done(orch):
            return
        orch.tick()
    raise AssertionError("condition not reached")


def test_swap_pick_to_depth_pick_runs_it() -> None:
    orch, pick_ik, built = classical_rig()
    assert orch.command("swap_model", task="pick", model="depth-pick")[0]
    orch.command("step")
    run_until(orch, lambda o: o.run_state is RunState.IDLE)
    assert built["pick:depth-pick"].starts == 1
    assert pick_ik.starts == 0


def test_depth_pick_runs_in_classical_only_mode() -> None:
    orch, pick_ik, built = classical_rig()
    orch.command("swap_model", task="pick", model="depth-pick")
    orch.command("set_strategy", step="pick", mode="classical_only")
    orch.command("step")
    run_until(orch, lambda o: o.run_state is RunState.IDLE)
    assert built["pick:depth-pick"].starts == 1


def test_takeover_uses_the_chosen_fallback() -> None:
    orch, pick_ik, built = classical_rig()
    ok, why = orch.command(
        "swap_model", task="pick_fallback", model="depth-pick"
    )
    assert ok, why
    orch.registry.get(Task.PICK).ticks = 50
    orch.command("step")
    run_until(orch, lambda o: o.supervisor.current is built["act"])
    assert orch.command("take_over")[0] is not False
    run_until(orch, lambda o: o.run_state is RunState.IDLE)
    assert built["pick_fallback:depth-pick"].starts == 1
    assert pick_ik.starts == 0


def test_ik_fallback_keeps_the_station_skill() -> None:
    orch, pick_ik, built = classical_rig()
    orch.command("swap_model", task="pick_fallback", model="depth-pick")
    orch.command("swap_model", task="pick_fallback", model="ik")
    stall = SkillStatus(SkillState.FAILED, FailReason.STALL)
    orch.registry.get(Task.PICK).outcomes = [stall]
    orch.command("step")
    run_until(orch, lambda o: o.run_state is RunState.IDLE)
    assert pick_ik.starts == 1


def test_same_classical_skill_runs_once() -> None:
    orch, _pick_ik, built = classical_rig()
    orch.command("swap_model", task="pick", model="depth-pick")
    orch.command("swap_model", task="pick_fallback", model="depth-pick")
    orch.command("step")
    run_until(orch, lambda o: o.run_state is RunState.IDLE)
    assert built["pick_fallback:depth-pick"].starts == 1
    assert built["pick:depth-pick"].starts == 0


def test_classical_runs_on_the_cpu_only() -> None:
    reg = classical_registry({})
    reg.swap(Task.PICK, "depth-pick")
    with pytest.raises(ModelError):
        reg.set_device(Task.PICK, "GPU")
    assert reg.set_device(Task.PICK, "CPU").device == "CPU"


def test_fake_mode_lists_the_classical_skills(tmp_path: Path) -> None:
    from shalemaro.hmi.fake import build_fake

    orch, _, _ = build_fake(load(), tmp_path, seed=1)
    views = {v.task: v for v in orch.snapshot().models}
    pick = {c.name: c.kind for c in views["pick"].candidates}
    assert pick["depth-pick"] == Kind.CLASSICAL
    place = {c.name for c in views["place_good"].candidates}
    assert "place-bin" in place
    assert views["pick_fallback"].active == "ik"
    assert orch.command("swap_model", task="pick", model="depth-pick")[0]
    assert orch.command("swap_model", task="place_fallback", model="place-bin")[
        0
    ]
