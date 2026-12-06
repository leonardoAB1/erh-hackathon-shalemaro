"""Known start poses: pre-move, its skips, cancel, monitors, save pose."""

import tomllib

import pytest

from shalemaro.config import (
    DEFAULT_CONFIG,
    load,
    merge_poses,
    parse,
    read_poses,
    save_pose,
)
from shalemaro.contracts import FailReason, Strategy
from shalemaro.fsm import RunState, Step
from shalemaro.models import Task
from shalemaro.orchestrator import Orchestrator
from shalemaro.policy.arm import JOINTS
from shalemaro.policy.fake_arm import FakeArm
from shalemaro.policy.ik_skill import PlanError
from shalemaro.policy.joints import resolve_pose
from shalemaro.policy.monitors import only_learned, stall_monitor
from shalemaro.policy.start_pose import NamedPoseSkill, StartPoseSkill
from shalemaro.skills import (
    GRASPED,
    HANDOVER,
    CycleContext,
    FakeSkill,
    Handover,
    SkillState,
    failed,
)
from shalemaro.supervisor import Chain, Supervisor

TICK_S = 0.05
MAX_POLLS = 5_000
PLAN_TIMEOUT_S = 10.0
GRIPPER = "gripper.pos"
POSE = {j: 20.0 for j in JOINTS}
GRIPPER_NOW = 15.0
WINDOW_S = 3.0
LIMIT_UNITS = 100.0
LIMIT_MARGIN_UNITS = 5.0
MIN_TIP_HEIGHT_M = 0.08
JAWS_DOWN_COS = -0.7
"""The approach axis points down within about 45 degrees."""


class Clock:
    def __init__(self, step: float = TICK_S) -> None:
        self.now = 0.0
        self.step = step

    def __call__(self) -> float:
        self.now += self.step
        return self.now


def wrap(arm: FakeArm, inner: FakeSkill, pose=POSE) -> StartPoseSkill:  # noqa: ANN001
    return StartPoseSkill(inner, "neutral", lambda: pose, arm, clock=Clock())


def poll_until_main(skill: StartPoseSkill) -> None:
    skill.premove.wait_planned(PLAN_TIMEOUT_S)
    for _ in range(MAX_POLLS):
        if skill.active is skill.skill:
            return
        assert skill.poll().state is SkillState.RUNNING
    raise AssertionError("never reached the start pose")


def test_far_from_the_pose_moves_there_first_keeping_the_gripper() -> None:
    arm = FakeArm()
    arm.joints[GRIPPER] = arm.targets[GRIPPER] = GRIPPER_NOW
    inner = FakeSkill("ACT", Strategy.LEARNED, "GPU")
    skill = wrap(arm, inner)
    skill.start(CycleContext(Step.PICK))
    assert inner.starts == 0
    assert skill.active is skill.premove
    assert skill.phase == "to neutral"
    poll_until_main(skill)
    assert inner.starts == 1
    for joint, value in POSE.items():
        if joint != GRIPPER:
            assert arm.joints[joint] == pytest.approx(value, abs=3.0)
    assert arm.joints[GRIPPER] == pytest.approx(GRIPPER_NOW)
    status = skill.poll()
    while status.state is SkillState.RUNNING:
        status = skill.poll()
    assert status.state is SkillState.DONE


def test_near_the_pose_starts_the_skill_at_once() -> None:
    arm = FakeArm(joints={j: 29.0 for j in JOINTS})
    inner = FakeSkill("ACT", Strategy.LEARNED)
    skill = wrap(arm, inner)
    skill.start(CycleContext(Step.PICK))
    assert inner.starts == 1
    assert skill.active is inner
    assert arm.sent == 0


@pytest.mark.parametrize(
    "extras",
    [
        {GRASPED: True},
        {HANDOVER: Handover("ACT", failed(FailReason.TAKE_OVER))},
    ],
)
def test_a_handover_starts_from_where_the_arm_is(extras: dict) -> None:
    arm = FakeArm()
    inner = FakeSkill("ik_pick", Strategy.IK)
    skill = wrap(arm, inner)
    skill.start(CycleContext(Step.PICK, extras=dict(extras)))
    assert inner.starts == 1
    assert arm.sent == 0


def test_no_taught_pose_starts_the_skill_at_once() -> None:
    arm = FakeArm()
    inner = FakeSkill("ACT")
    skill = wrap(arm, inner, pose=None)
    skill.start(CycleContext(Step.PICK))
    assert inner.starts == 1


def test_cancel_during_the_pre_move_holds_and_never_starts() -> None:
    arm = FakeArm()
    inner = FakeSkill("ACT")
    skill = wrap(arm, inner)
    skill.start(CycleContext(Step.PICK))
    skill.premove.wait_planned(PLAN_TIMEOUT_S)
    skill.poll()
    skill.cancel()
    assert arm.holds == 1
    assert skill.poll().reason is FailReason.CANCELLED
    assert inner.starts == 0


def test_cancel_during_the_skill_cancels_it() -> None:
    arm = FakeArm()
    inner = FakeSkill("ACT", ticks=100)
    skill = wrap(arm, inner)
    skill.start(CycleContext(Step.PICK))
    poll_until_main(skill)
    skill.cancel()
    assert inner.cancels == 1
    assert skill.poll().reason is FailReason.CANCELLED
    # Safe when nothing runs.
    skill.cancel()


def test_the_wrapper_is_the_skill_to_the_supervisor() -> None:
    inner = FakeSkill("ACT", Strategy.LEARNED, "GPU")
    inner.loaded = lambda: True  # type: ignore[attr-defined]
    skill = wrap(FakeArm(), inner)
    assert (skill.name, skill.strategy, skill.device) == (
        "ACT",
        Strategy.LEARNED,
        "GPU",
    )
    assert skill.loaded()


def test_take_over_during_the_pre_move_counts_a_learned_failure() -> None:
    arm = FakeArm()
    learned = wrap(arm, FakeSkill("ACT", Strategy.LEARNED, ticks=100))
    fallback = FakeSkill("ik_pick", Strategy.IK)
    seen: list = []

    def monitor(ctx, skill, elapsed):  # noqa: ANN001, ANN202
        seen.append(skill)

    sup = Supervisor({Step.PICK: Chain(Step.PICK, learned, fallback)})
    sup.monitors.append(monitor)
    sup.begin(CycleContext(Step.PICK), 0.0)
    learned.premove.wait_planned(PLAN_TIMEOUT_S)
    sup.tick(0.1)
    assert seen == []  # no monitor during the pre-move
    assert sup.can_take_over
    assert sup.take_over(0.2)
    assert sup.learned_failures[Step.PICK] == 1
    assert sup.current is fallback
    assert fallback.starts == 1
    assert arm.holds == 1


def test_a_failing_pre_move_still_runs_the_skill() -> None:
    arm = FakeArm()
    inner = FakeSkill("ACT")
    skill = wrap(arm, inner)

    def broken(ctx, joints):  # noqa: ANN001, ANN202
        raise PlanError(FailReason.OUT_OF_REACH, "out of reach")

    skill.premove.plan = broken  # type: ignore[method-assign]
    skill.start(CycleContext(Step.PICK))
    skill.premove.wait_planned(PLAN_TIMEOUT_S)
    assert skill.poll().state is SkillState.RUNNING
    assert inner.starts == 1
    assert "out of reach" in skill.note


def test_a_pre_move_that_never_arrives_gives_up_and_runs_the_skill() -> None:
    arm = FakeArm(frozen=True)
    inner = FakeSkill("ACT")
    skill = wrap(arm, inner)
    skill.premove.timeout_s = TICK_S
    skill.start(CycleContext(Step.PICK))
    poll_until_main(skill)
    assert inner.starts == 1
    assert "timed out" in skill.note


def test_a_pose_that_fails_to_load_still_runs_the_skill() -> None:
    def missing():  # noqa: ANN202
        raise KeyError("no pose")

    inner = FakeSkill("ACT")
    skill = StartPoseSkill(inner, "neutral", missing, FakeArm(), Clock())
    skill.start(CycleContext(Step.PICK))
    assert inner.starts == 1
    assert "no pose" in skill.note


def test_no_monitor_fails_the_step_during_the_pre_move() -> None:
    arm = FakeArm(frozen=True)
    learned = wrap(arm, FakeSkill("ACT", Strategy.LEARNED, ticks=3))
    sup = Supervisor({Step.PICK: Chain(Step.PICK, learned, None)})
    sup.monitors.append(stall_monitor(arm, window_s=WINDOW_S))
    sup.begin(CycleContext(Step.PICK), 0.0)
    learned.premove.wait_planned(PLAN_TIMEOUT_S)
    now = 0.0
    outcome = None
    for _ in range(MAX_POLLS):
        now += TICK_S
        outcome = sup.tick(now)
        if outcome is not None:
            break
    assert outcome is not None and outcome.ok


def test_best_effort_home_tries_the_fallback_then_carries_on() -> None:
    arm = FakeArm(frozen=True)
    tried: list[str] = []

    def source(name, pose):  # noqa: ANN001, ANN202
        return lambda: tried.append(name) or pose

    home = NamedPoseSkill(
        "home",
        source("neutral", None),
        arm,
        clock=Clock(),
        best_effort=True,
        fallback=source("vla_rest", dict(POSE)),
        timeout_s=TICK_S,
    )
    home.start(CycleContext(Step.HOME))
    status = home.poll()
    for _ in range(MAX_POLLS):
        home.wait_planned(PLAN_TIMEOUT_S)
        status = home.poll()
        if status.state is not SkillState.RUNNING:
            break
    assert status.state is SkillState.DONE
    assert tried == ["neutral", "vla_rest"]
    assert "carrying on" in home.note  # the fallback timed out too
    home.start(CycleContext(Step.HOME))
    home.cancel()
    assert home.poll().reason is FailReason.CANCELLED


def test_learned_only_monitors_leave_the_pre_move_alone() -> None:
    calls: list = []
    watched = only_learned(lambda c, s, e: calls.append(s))
    learned = wrap(FakeArm(), FakeSkill("ACT", Strategy.LEARNED, ticks=100))
    sup = Supervisor({Step.PICK: Chain(Step.PICK, learned, None)})
    sup.monitors.append(watched)
    sup.begin(CycleContext(Step.PICK), 0.0)
    learned.premove.wait_planned(PLAN_TIMEOUT_S)
    sup.tick(0.1)
    assert calls == []


def test_the_stall_window_starts_again_with_each_phase() -> None:
    arm = FakeArm(frozen=True)
    monitor = stall_monitor(arm, window_s=WINDOW_S)
    ctx = CycleContext(Step.PICK)
    first, second = FakeSkill("premove"), FakeSkill("ACT")
    assert monitor(ctx, first, 0.0) is None
    # The second phase starts late in the step: no stall before its own
    # window is over.
    assert monitor(ctx, second, 5.0) is None
    assert monitor(ctx, second, 5.0 + WINDOW_S - 0.5) is None
    assert monitor(ctx, second, 5.0 + WINDOW_S + 0.5) is FailReason.STALL


def test_named_pose_reads_the_pose_when_it_starts() -> None:
    arm = FakeArm()
    poses = {"now": None}
    skill = NamedPoseSkill("home", lambda: poses["now"], arm, clock=Clock())
    skill.start(CycleContext(Step.HOME))
    skill.wait_planned(PLAN_TIMEOUT_S)
    assert skill.poll().state is SkillState.FAILED
    poses["now"] = dict(POSE)
    skill.start(CycleContext(Step.HOME))
    skill.wait_planned(PLAN_TIMEOUT_S)
    for _ in range(MAX_POLLS):
        if skill.poll().state is not SkillState.RUNNING:
            break
    assert arm.joints == pytest.approx(POSE, abs=3.0)


# --- config -----------------------------------------------------------------


def test_default_config_start_poses() -> None:
    config = load(DEFAULT_CONFIG)
    assert config.home_pose == "neutral"
    assert config.start_pose == "neutral"
    assert config.fallback_pose == "vla_rest"
    picks = {s.name: s.start_pose for s in config.models[Task.PICK]}
    for name in ("ACT", "smolvla-ft", "smolvla-ft2", "SmolVLA-h100gpu"):
        assert picks[name] == "vla_rest"
    assert picks["depth-pick"] == ""
    assert "start_pose" not in config.models[Task.PICK][0].options


def test_placeholder_neutral_falls_back_to_vla_rest() -> None:
    raw = tomllib.loads(DEFAULT_CONFIG.read_text())
    pose, used, _ = resolve_pose(raw, "neutral", "vla_rest")
    assert used == "neutral" and pose is not None
    raw["poses"]["neutral"]["placeholder"] = True
    pose, used, why = resolve_pose(raw, "neutral", "vla_rest")
    assert used == "vla_rest"
    assert "placeholder" in why
    assert pose is not None
    assert pose["shoulder_lift.pos"] == pytest.approx(-97.0)
    none, used, _ = resolve_pose({}, "neutral", "vla_rest")
    assert none is None and used == ""


def test_default_neutral_is_inside_the_limits_and_above_the_table() -> None:
    pytest.importorskip("numpy")
    from shalemaro.policy.joints import ArmJoints
    from shalemaro.policy.kinematics import Kinematics

    raw = tomllib.loads(DEFAULT_CONFIG.read_text())
    pose, used, _ = resolve_pose(raw, "neutral")
    assert used == "neutral" and pose is not None
    for joint, value in pose.items():
        if joint != GRIPPER:
            assert abs(value) <= LIMIT_UNITS - LIMIT_MARGIN_UNITS
    kin = Kinematics()
    T = kin.fk(ArmJoints.from_config(raw["arm"]).to_radians(pose))
    assert T[2, 3] > MIN_TIP_HEIGHT_M
    assert T[2, 2] < JAWS_DOWN_COS


def test_save_pose_writes_the_override_and_load_merges_it(tmp_path) -> None:  # noqa: ANN001
    path = tmp_path / "poses.toml"
    save_pose(path, "neutral", {j: 1.234 for j in JOINTS})
    save_pose(path, "vla_rest", {j: 2.0 for j in JOINTS})
    saved = read_poses(path)
    assert set(saved) == {"neutral", "vla_rest"}
    assert saved["neutral"]["shoulder_pan"] == pytest.approx(1.23)
    config = load(DEFAULT_CONFIG, path)
    pose, used, _ = resolve_pose(config.raw, "neutral", "vla_rest")
    assert used == "neutral"
    assert pose == {j: pytest.approx(1.23) for j in JOINTS}
    # The tracked file is untouched, and without the override it is as
    # before.
    tracked = load(DEFAULT_CONFIG).raw["poses"]["neutral"]
    assert tracked["shoulder_pan"] != pytest.approx(1.23)
    with pytest.raises(ValueError):
        save_pose(path, "../x", {})


def test_merge_keeps_the_other_poses() -> None:
    data = parse(tomllib.loads(DEFAULT_CONFIG.read_text())).raw
    merged = merge_poses(data, {"neutral": {"shoulder_pan": 5.0}})
    assert "inspect" in merged["poses"]
    assert merged["poses"]["neutral"] == {"shoulder_pan": 5.0}


# --- the save_pose command --------------------------------------------------


def orchestrator() -> Orchestrator:
    return Orchestrator(
        load(),
        object(),  # type: ignore[arg-type]
        {Step.HOME: (None, FakeSkill("home", Strategy.TAUGHT))},
    )


def test_save_pose_command() -> None:
    orch = orchestrator()
    assert orch.command("save_pose", pose="neutral") == (
        False,
        "Saving poses is not available",
    )
    saved: list[str] = []
    orch.pose_saver = lambda name: saved.append(name) or f"saved {name}"
    assert orch.command("save_pose", pose="neutral") == (True, "")
    assert saved == ["neutral"]
    orch.run_state = RunState.RUNNING
    ok, why = orch.command("save_pose", pose="neutral")
    assert not ok and why == "Stop the run first"


def test_station_pose_saver_writes_and_updates_live(tmp_path) -> None:  # noqa: ANN001
    pytest.importorskip("numpy")
    from shalemaro.station import pose_saver

    raw: dict = {"poses": {}}
    arm = FakeArm(joints={j: 7.0 for j in JOINTS})
    path = tmp_path / "poses.toml"
    message = pose_saver(arm, raw, path)("neutral")
    assert str(path) in message
    assert raw["poses"]["neutral"]["shoulder_pan"] == pytest.approx(7.0)
    assert read_poses(path)["neutral"]["gripper"] == pytest.approx(7.0)
