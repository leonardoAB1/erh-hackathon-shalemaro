"""Tests the operator starts from the HMI, on a fake cell and arm."""

import math
from dataclasses import dataclass, field

import numpy as np
import pytest

from shalemaro import cell_tests
from shalemaro.cell_tests import (
    Candidate,
    RecalJob,
    TestError,
    base_change,
    install_calibration,
    tag_gap,
)
from shalemaro.contracts import (
    WORLD,
    CalibrationView,
    FailReason,
    Pose,
    RecalView,
    Strategy,
    to_jsonable,
)
from shalemaro.fsm import RunState, Step
from shalemaro.perception import handeye
from shalemaro.policy.fake_arm import FakeArm
from shalemaro.policy.ik_skill import HOVER_HEIGHT_M, IkHoverSkill
from shalemaro.skills import CycleContext, FakeSkill, SkillState, failed
from tests.test_ik_skill import (
    INSPECT,
    PLAN_TIMEOUT_S,
    T_base_world,
    arm_joints,  # noqa: F401 - fixture
    kin,  # noqa: F401 - fixture
    run,
)
from tests.test_ik_skill import Clock as SkillClock
from tests.test_orchestrator import make_rig

GAP_M = 0.007
HOVER_TICKS = 3
JOB_TIMEOUT_S = 5.0


@dataclass
class Bench:
    """A ``TestBench`` with scripted answers."""

    gap: float | None = GAP_M
    hover: FakeSkill = field(
        default_factory=lambda: FakeSkill(
            "ik_hover", Strategy.IK, ticks=HOVER_TICKS
        )
    )
    installs: int = 0
    starts: int = 0

    def calibration(self) -> CalibrationView:
        return CalibrationView(True, "gripper_tag", 1.0, 2.0)

    def tag_gap_m(self, joints: dict[str, float] | None = None) -> float:
        if self.gap is None:
            raise TestError("Gripper tag 20 not seen")
        return self.gap

    def hover_skill(self) -> FakeSkill:
        return self.hover

    def recalibration(self) -> RecalView:
        return RecalView()

    def recalibrate(self) -> None:
        self.starts += 1

    def install(self) -> str:
        self.installs += 1
        return "installed"


def rig_with_bench(bench: Bench | None = None, **kwargs):  # noqa: ANN003, ANN201
    rig = make_rig(**kwargs)
    rig.orch.bench = bench or Bench()
    return rig


def test_tests_are_refused_without_a_bench() -> None:
    rig = make_rig()
    ok, why = rig.orch.command("run_test", test="home")
    assert not ok
    assert "not available" in why
    assert not rig.orch.snapshot().tests.available


def test_tests_are_refused_while_a_cycle_runs() -> None:
    rig = rig_with_bench()
    rig.orch.command("start")
    ok, why = rig.orch.command("run_test", test="home")
    assert not ok
    assert why == "Stop the run first"


def test_calibration_check_does_not_move() -> None:
    rig = rig_with_bench()
    assert rig.orch.command("run_test", test="calib_check") == (True, "")
    last = rig.orch.snapshot().tests.last
    assert last.ok
    assert last.tag_gap_mm == pytest.approx(GAP_M * 1e3)
    assert rig.orch.run_state is RunState.IDLE
    assert rig.home.starts == 0


def test_calibration_check_fails_with_the_reason() -> None:
    rig = rig_with_bench(Bench(gap=None))
    ok, why = rig.orch.command("run_test", test="calib_check")
    assert not ok
    assert "not seen" in why
    assert not rig.orch.last_test.ok


def test_calibration_check_fails_over_tolerance() -> None:
    rig = rig_with_bench(Bench(gap=cell_tests.GAP_OK_M * 2))
    rig.orch.command("run_test", test="calib_check")
    assert not rig.orch.last_test.ok


def test_home_test_runs_once_and_stops() -> None:
    rig = rig_with_bench()
    assert rig.orch.command("run_test", test="home") == (True, "")
    assert rig.orch.snapshot().tests.running == "home"
    rig.run()
    assert rig.orch.run_state is RunState.STOPPED
    assert rig.home.starts == 1
    assert rig.pick.starts == 0
    assert rig.orch.last_test.ok
    assert rig.cycles == []
    assert rig.orch.snapshot().tests.running == ""


def test_pick_test_surveys_and_picks_the_first_block() -> None:
    rig = rig_with_bench()
    rig.orch.command("run_test", test="pick")
    rig.run()
    assert rig.cell.surveys == 1
    assert rig.pick.last_ctx.target == rig.cell.blocks[0].pose
    assert rig.orch.run_state is RunState.STOPPED
    assert rig.cell.inspections == 0


def test_pick_test_without_a_block_does_not_move() -> None:
    rig = rig_with_bench()
    rig.cell.blocks = []
    ok, why = rig.orch.command("run_test", test="pick")
    assert not ok
    assert why == "No block in the pick area"
    assert rig.pick.starts == 0
    assert rig.orch.run_state is RunState.IDLE


def test_place_test_needs_a_seen_tray() -> None:
    rig = rig_with_bench()
    ok, _ = rig.orch.command("run_test", test="place_good")
    assert not ok
    rig.orch._survey_for_test()
    assert rig.orch.command("run_test", test="place_good") == (True, "")
    rig.run()
    assert rig.place.last_ctx.station.id == "good"


def test_failed_test_reports_the_reason() -> None:
    rig = rig_with_bench(pick_outcomes=[failed(FailReason.NO_GRASP)])
    rig.pick_ik.outcomes = [failed(FailReason.OUT_OF_REACH, "too far")]
    rig.orch.command("run_test", test="pick")
    rig.run()
    last = rig.orch.last_test
    assert not last.ok
    assert "out_of_reach" in last.message
    assert rig.orch.run_state is RunState.STOPPED


def test_hover_runs_only_the_hover_skill() -> None:
    bench = Bench()
    rig = rig_with_bench(bench)
    assert rig.orch.command("run_test", test="hover", target="good") == (
        True,
        "",
    )
    assert rig.orch.step is Step.PICK
    rig.run()
    assert bench.hover.starts == 1
    assert rig.pick.starts == 0
    assert rig.pick_ik.starts == 0
    assert bench.hover.last_ctx.target == rig.cell.tags[1]


def test_hover_rejects_a_station_that_is_not_a_target() -> None:
    rig = rig_with_bench()
    ok, why = rig.orch.command("run_test", test="hover", target="inspect")
    assert not ok
    assert "pick area or a tray" in why


def test_stop_during_a_test_goes_home() -> None:
    bench = Bench()
    bench.hover.ticks = 100
    rig = rig_with_bench(bench)
    rig.orch.command("run_test", test="hover", target="good")
    rig.orch.tick()
    assert rig.orch.command("stop") == (True, "")
    rig.run(until=lambda o: o.run_state is RunState.STOPPED)
    assert rig.home.starts == 1
    assert bench.hover.cancels == 1
    assert rig.orch.last_test.message == "Stopped by the operator"


def test_estop_during_a_test_releases_the_arm() -> None:
    bench = Bench()
    bench.hover.ticks = 100
    rig = rig_with_bench(bench)
    rig.orch.command("run_test", test="hover", target="good")
    rig.orch.tick()
    rig.orch.command("estop")
    assert rig.cell.stopped == 1
    assert rig.orch.run_state is RunState.ABORTED
    assert not rig.orch.last_test.ok
    assert rig.orch.snapshot().tests.running == ""


def test_pause_during_a_test_ends_it_held() -> None:
    bench = Bench()
    bench.hover.ticks = 100
    rig = rig_with_bench(bench)
    rig.orch.command("run_test", test="hover", target="good")
    rig.orch.tick()
    rig.orch.command("pause")
    assert rig.orch.run_state is RunState.STOPPED
    assert bench.hover.cancels == 1


def test_recalibrate_and_install_go_to_the_bench() -> None:
    bench = Bench()
    rig = rig_with_bench(bench)
    assert rig.orch.command("recalibrate") == (True, "")
    assert rig.orch.command("install_calibration") == (True, "")
    assert (bench.starts, bench.installs) == (1, 1)


def test_snapshot_carries_the_tests_view_as_json() -> None:
    rig = rig_with_bench()
    rig.orch.command("run_test", test="calib_check")
    data = to_jsonable(rig.orch.snapshot())
    assert data["tests"]["available"]
    assert data["tests"]["calibration"]["source"] == "gripper_tag"
    assert data["tests"]["last"]["name"] == "calib_check"


def test_tag_gap_is_zero_when_the_camera_agrees() -> None:
    T_world_base = np.eye(4)
    T_world_base[:3, 3] = [0.2, 0.0, 0.0]
    T_base_tag = np.eye(4)
    T_base_tag[:3, 3] = [0.3, 0.1, 0.05]
    seen = T_world_base @ T_base_tag
    assert tag_gap(T_world_base, T_base_tag, seen) == pytest.approx(0.0)
    shifted = T_world_base.copy()
    shifted[0, 3] += 0.01
    assert tag_gap(shifted, T_base_tag, seen) == pytest.approx(0.01)


def test_base_change_reports_shift_and_turn() -> None:
    old = np.eye(4)
    new = np.eye(4)
    angle = math.radians(3.0)
    new[:2, :2] = [
        [math.cos(angle), -math.sin(angle)],
        [math.sin(angle), math.cos(angle)],
    ]
    new[:3, 3] = [0.003, 0.004, 0.0]
    shift, turn = base_change(old, new)
    assert shift == pytest.approx(0.005)
    assert turn == pytest.approx(3.0)


def test_install_keeps_a_backup_and_the_other_cameras(tmp_path) -> None:  # noqa: ANN001
    path = tmp_path / "calibration.json"
    old = handeye.Calibration(
        T_world_base=np.eye(4),
        T_world_cam={"inspect": np.eye(4), "overhead": np.eye(4)},
        world_source="tape_corners",
    )
    handeye.save(old, path)
    moved = np.eye(4)
    moved[0, 3] = 0.1
    candidate = handeye.Calibration(
        T_world_base=moved,
        T_world_cam={"overhead": moved},
        world_source="gripper_tag",
    )
    install_calibration(candidate, path)
    loaded = handeye.load(path)
    assert loaded.world_source == "gripper_tag"
    assert set(loaded.T_world_cam) == {"inspect", "overhead"}
    assert np.allclose(loaded.T_world_cam["overhead"], moved)
    backups = list(tmp_path.glob("calibration.*.json"))
    assert len(backups) == 1
    assert handeye.load(backups[0]).world_source == "tape_corners"


def test_recal_job_reaches_installable() -> None:
    def work(progress) -> Candidate:  # noqa: ANN001
        progress("fitting")
        return Candidate("calibration", RecalView(frames=10, median_px=2.0))

    job = RecalJob(work)
    job.start()
    job.wait(JOB_TIMEOUT_S)
    view = job.view()
    assert view.stage == "done"
    assert view.installable
    assert job.candidate.calibration == "calibration"
    job.installed()
    assert not job.view().installable
    assert job.candidate is None


def test_recal_job_shows_the_failure() -> None:
    def work(progress) -> Candidate:  # noqa: ANN001
        raise ValueError("no still frames")

    job = RecalJob(work)
    job.start()
    job.wait(JOB_TIMEOUT_S)
    view = job.view()
    assert view.stage == "failed"
    assert view.detail == "no still frames"
    assert not view.installable


def test_hover_skill_holds_above_the_target_then_goes_home(
    kin,  # noqa: F811
    arm_joints,  # noqa: F811
) -> None:
    arm = FakeArm()
    gaps: list[dict] = []
    skill = IkHoverSkill(
        arm,
        kin,
        arm_joints,
        INSPECT,
        T_base_world(),
        hold_s=0.1,
        clock=SkillClock(),
    )
    skill.on_hold = lambda measured: gaps.append(measured) or GAP_M
    target = Pose(WORLD, 0.42, 0.05, 0.0, yaw=0.3)
    ctx = cell_tests_ctx(target)
    status = run(skill, ctx)
    assert status.state is SkillState.DONE, status
    assert skill.wait_planned(PLAN_TIMEOUT_S)
    assert skill.point[2] == pytest.approx(HOVER_HEIGHT_M)
    assert skill.reach_error_m < 0.01
    assert skill.tag_gap_m == GAP_M
    assert len(gaps) == 1
    for joint, value in INSPECT.items():
        if joint != "gripper.pos":
            assert arm.joints[joint] == pytest.approx(value, abs=3.0)


def test_hover_skill_without_a_target_fails(kin, arm_joints) -> None:  # noqa: F811
    skill = IkHoverSkill(
        FakeArm(), kin, arm_joints, INSPECT, T_base_world(), clock=SkillClock()
    )
    status = run(skill, cell_tests_ctx(None))
    assert status.reason is FailReason.ERROR


def cell_tests_ctx(target: Pose | None) -> CycleContext:
    return CycleContext(Step.PICK, target=target)
