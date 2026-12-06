import threading
import time
import tomllib

import numpy as np
import pytest

from shalemaro.config import DEFAULT_CONFIG
from shalemaro.contracts import (
    BASE,
    WORLD,
    Block,
    FailReason,
    Locator,
    Pose,
    Station,
    StationRole,
    Strategy,
)
from shalemaro.fsm import Step
from shalemaro.policy.arm import JOINTS
from shalemaro.policy.fake_arm import FakeArm
from shalemaro.policy.ik_skill import (
    IkPickSkill,
    IkPlaceSkill,
    TaughtPoseSkill,
    to_base,
)
from shalemaro.policy.joints import ArmJoints, GripperSettings
from shalemaro.policy.kinematics import Kinematics
from shalemaro.policy.monitors import (
    gripper_tag_pose,
    joint_limit_monitor,
    only_learned,
    pose_error_monitor,
    stall_monitor,
)
from shalemaro.policy.teach import teach
from shalemaro.skills import (
    GRASPED,
    CycleContext,
    FakeSkill,
    SkillState,
    SkillStatus,
)

TICK_S = 0.05
PLAN_TIMEOUT_S = 10.0
START_BUDGET_S = 0.02
"""start() must return within this, however long planning takes."""
MAX_POLLS = 20_000
BASE_IN_WORLD_X = 0.2
"""The robot base sits 0.2 m along world x in these tests."""
INSPECT = {
    "shoulder_pan.pos": 0.0,
    "shoulder_lift.pos": -20.0,
    "elbow_flex.pos": 20.0,
    "wrist_flex.pos": 0.0,
    "wrist_roll.pos": 0.0,
    "gripper.pos": 30.0,
}


class Clock:
    def __init__(self, step: float = TICK_S) -> None:
        self.now = 0.0
        self.step = step

    def __call__(self) -> float:
        self.now += self.step
        return self.now


@pytest.fixture(scope="module")
def kin() -> Kinematics:
    return Kinematics()


@pytest.fixture(scope="module")
def arm_joints() -> ArmJoints:
    data = tomllib.loads(DEFAULT_CONFIG.read_text())
    return ArmJoints.from_config(data["arm"])


def T_base_world() -> np.ndarray:
    T = np.eye(4)
    T[0, 3] = -BASE_IN_WORLD_X
    return T


def run(skill, ctx, polls: int = MAX_POLLS):
    skill.start(ctx)
    assert skill.wait_planned(PLAN_TIMEOUT_S)
    for _ in range(polls):
        status = skill.poll()
        if status.state is not SkillState.RUNNING:
            return status
    raise AssertionError("skill never finished")


def pick(kin, arm_joints, arm):
    return IkPickSkill(
        arm,
        kin,
        arm_joints,
        INSPECT,
        T_base_world=T_base_world(),
        gripper=GripperSettings(open=40.0, close=0.0, empty=3.0),
        clock=Clock(),
    )


def block_ctx(x: float, y: float, z: float = 0.015) -> CycleContext:
    block = Block("b1", Pose(WORLD, x, y, z, yaw=0.4))
    return CycleContext(Step.PICK, block=block)


def test_to_base_moves_world_poses():
    pose = to_base(Pose(WORLD, 0.4, 0.1, 0.0, 0.2), T_base_world())
    assert pose.frame == BASE
    assert pose.x == pytest.approx(0.4 - BASE_IN_WORLD_X)
    assert to_base(Pose("cam_overhead", 0, 0, 0), T_base_world()) is None
    assert to_base(Pose(WORLD, 0, 0, 0), None) is None


def test_pick_reaches_done_and_presents(kin, arm_joints):
    arm = FakeArm()
    skill = pick(kin, arm_joints, arm)
    status = run(skill, block_ctx(0.42, 0.05))
    assert status.state is SkillState.DONE, status
    assert skill.strategy is Strategy.IK
    assert skill.device == "CPU"
    assert arm.holding
    for joint in JOINTS[:-1]:
        assert arm.joints[joint] == pytest.approx(INSPECT[joint], abs=3.0)
    # The jaws stay closed on the block at the inspect pose.
    assert arm.targets["gripper.pos"] == 0.0


def test_pick_missed_grasp_is_no_grasp(kin, arm_joints):
    arm = FakeArm(misses=1)
    status = run(pick(kin, arm_joints, arm), block_ctx(0.42, 0.05))
    assert status.state is SkillState.FAILED
    assert status.reason is FailReason.NO_GRASP


def test_pick_out_of_reach(kin, arm_joints):
    arm = FakeArm()
    status = run(pick(kin, arm_joints, arm), block_ctx(1.5, 0.0))
    assert status.reason is FailReason.OUT_OF_REACH
    assert arm.sent == 0


def test_pick_without_hand_eye_fails(kin, arm_joints):
    arm = FakeArm()
    skill = IkPickSkill(arm, kin, arm_joints, INSPECT, clock=Clock())
    status = run(skill, block_ctx(0.42, 0.05))
    assert status.reason is FailReason.ERROR


def test_place_reaches_done_and_opens(kin, arm_joints):
    arm = FakeArm(holding=True)
    arm.joints["gripper.pos"] = arm.held
    tray = Station(
        "good",
        StationRole.GOOD_TRAY,
        "Good tray",
        Locator.TAG,
        "overhead",
        tag=3,
        pose=Pose(WORLD, 0.4, -0.1, 0.0, yaw=1.0),
    )
    skill = IkPlaceSkill(
        arm, kin, arm_joints, T_base_world=T_base_world(), clock=Clock()
    )
    status = run(skill, CycleContext(Step.PLACE, station=tray))
    assert status.state is SkillState.DONE, status
    assert not arm.holding
    assert arm.joints["gripper.pos"] == pytest.approx(
        GripperSettings().open, abs=1.0
    )


def test_taught_pose_goes_there():
    arm = FakeArm()
    home = {j: 10.0 for j in JOINTS}
    skill = TaughtPoseSkill("home", home, arm, clock=Clock())
    status = run(skill, CycleContext(Step.HOME))
    assert status.state is SkillState.DONE
    assert skill.strategy is Strategy.TAUGHT
    assert skill.name == "taught_home"
    assert arm.joints == pytest.approx(home, abs=0.5)


def test_cancel_holds(kin, arm_joints):
    arm = FakeArm()
    skill = pick(kin, arm_joints, arm)
    skill.start(block_ctx(0.42, 0.05))
    assert skill.wait_planned(PLAN_TIMEOUT_S)
    for _ in range(10):
        skill.poll()
    assert arm.sent > 0
    skill.cancel()
    assert arm.holds == 1
    assert skill.poll().reason is FailReason.CANCELLED
    sent = arm.sent
    skill.poll()
    assert arm.sent == sent
    # Safe when nothing runs.
    TaughtPoseSkill("home", INSPECT, FakeArm()).cancel()


class SlowKinematics:
    """Kinematics whose solve blocks until released."""

    def __init__(self, kin: Kinematics) -> None:
        self.kin = kin
        self.release = threading.Event()

    def solve_top_down(self, *args, **kwargs):
        self.release.wait(PLAN_TIMEOUT_S)
        return self.kin.solve_top_down(*args, **kwargs)

    def fk(self, q):
        return self.kin.fk(q)


def test_start_returns_at_once_while_planning(kin, arm_joints):
    slow = SlowKinematics(kin)
    arm = FakeArm()
    skill = IkPickSkill(
        arm, slow, arm_joints, INSPECT, T_base_world(), clock=Clock()
    )
    began = time.perf_counter()
    skill.start(block_ctx(0.42, 0.05))
    assert time.perf_counter() - began < START_BUDGET_S
    assert skill.poll().state is SkillState.RUNNING
    assert skill.phase == "planning"
    assert arm.sent == 0
    slow.release.set()
    assert skill.wait_planned(PLAN_TIMEOUT_S)
    status = SkillStatus(SkillState.RUNNING)
    for _ in range(MAX_POLLS):
        status = skill.poll()
        if status.state is not SkillState.RUNNING:
            break
    assert status.state is SkillState.DONE


def test_cancel_during_planning_drops_the_plan(kin, arm_joints):
    slow = SlowKinematics(kin)
    arm = FakeArm()
    skill = IkPickSkill(
        arm, slow, arm_joints, INSPECT, T_base_world(), clock=Clock()
    )
    skill.start(block_ctx(0.42, 0.05))
    skill.cancel()
    assert arm.holds == 1
    slow.release.set()
    assert skill.wait_planned(PLAN_TIMEOUT_S)
    for _ in range(5):
        assert skill.poll().reason is FailReason.CANCELLED
    assert arm.sent == 0


def test_out_of_reach_found_while_planning(kin, arm_joints):
    slow = SlowKinematics(kin)
    arm = FakeArm()
    skill = IkPickSkill(
        arm, slow, arm_joints, INSPECT, T_base_world(), clock=Clock()
    )
    skill.start(block_ctx(1.5, 0.0))
    assert skill.poll().state is SkillState.RUNNING
    slow.release.set()
    assert skill.wait_planned(PLAN_TIMEOUT_S)
    assert skill.poll().reason is FailReason.OUT_OF_REACH
    assert arm.sent == 0


def test_stall_monitor_fires_on_a_jammed_arm():
    arm = FakeArm(frozen=True)
    monitor = stall_monitor(arm, window_s=1.0, min_motion=1.0)
    skill = FakeSkill("x")
    ctx = CycleContext(Step.PICK)
    reasons = [monitor(ctx, skill, t * 0.1) for t in range(30)]
    assert reasons[5] is None
    assert reasons[-1] is FailReason.STALL


def test_stall_monitor_quiet_while_moving():
    arm = FakeArm(rate=1.0)
    arm.send_targets({"shoulder_pan.pos": 100.0})
    monitor = stall_monitor(arm, window_s=1.0, min_motion=1.0)
    skill = FakeSkill("x")
    ctx = CycleContext(Step.PICK)
    assert all(monitor(ctx, skill, t * 0.1) is None for t in range(30))


def test_pose_error_monitor(kin):
    q = np.zeros(5)
    fk = lambda: kin.fk(q)  # noqa: E731
    T = np.eye(4)
    seen = kin.fk(q)
    ok = pose_error_monitor(lambda: seen, fk, T, tol=0.01)
    ctx = CycleContext(Step.PICK)
    assert ok(ctx, FakeSkill("x"), 0.0) is None
    off = seen.copy()
    off[0, 3] += 0.05
    bad = pose_error_monitor(lambda: off, fk, T, tol=0.01)
    assert bad(ctx, FakeSkill("x"), 0.0) is FailReason.POSE_ERROR
    unseen = pose_error_monitor(lambda: None, fk, T, tol=0.01)
    assert unseen(ctx, FakeSkill("x"), 0.0) is None


LOW_TIP_BASE = (0.22, -0.08, 0.02)
"""A tip low over the table, away from the block: where a learned policy
might leave the arm."""


def low_pose(kin, arm_joints, gripper: float) -> dict[str, float]:
    sol = kin.solve_top_down(np.array(LOW_TIP_BASE), 0.0, None, 0.15)
    assert sol is not None
    return {**arm_joints.to_robot(sol.q), "gripper.pos": gripper}


def labels(skill, ctx, arm) -> list[str]:
    return [w.label for w in skill.plan(ctx, arm.read_joints())]


def test_pick_from_a_low_pose_rises_first(kin, arm_joints):
    arm = FakeArm(joints=low_pose(kin, arm_joints, 20.0))
    skill = pick(kin, arm_joints, arm)
    ctx = block_ctx(0.42, 0.05)
    assert labels(skill, ctx, arm)[:2] == ["clear", "pre_grasp"]
    status = run(skill, ctx)
    assert status.state is SkillState.DONE, status
    assert arm.holding


def test_pick_from_home_does_not_rise(kin, arm_joints):
    arm = FakeArm(joints=dict(INSPECT))
    skill = pick(kin, arm_joints, arm)
    assert labels(skill, block_ctx(0.42, 0.05), arm)[0] == "pre_grasp"


def test_pick_takes_over_with_the_block_in_the_jaws(kin, arm_joints):
    arm = FakeArm(joints=low_pose(kin, arm_joints, 0.0), holding=True)
    arm.joints["gripper.pos"] = arm.held
    skill = pick(kin, arm_joints, arm)
    ctx = block_ctx(0.42, 0.05)
    ctx.extras[GRASPED] = True
    assert labels(skill, ctx, arm) == ["close", "lift", "inspect"]
    status = run(skill, ctx)
    assert status.state is SkillState.DONE, status
    assert arm.holding
    for joint in JOINTS[:-1]:
        assert arm.joints[joint] == pytest.approx(INSPECT[joint], abs=3.0)


def test_pick_ignores_grasped_when_the_jaws_read_empty(kin, arm_joints):
    arm = FakeArm(joints=low_pose(kin, arm_joints, 0.0))
    skill = pick(kin, arm_joints, arm)
    ctx = block_ctx(0.42, 0.05)
    ctx.extras[GRASPED] = True
    assert "descend" in labels(skill, ctx, arm)


def test_place_from_a_low_pose_rises_first(kin, arm_joints):
    arm = FakeArm(joints=low_pose(kin, arm_joints, 0.0), holding=True)
    arm.joints["gripper.pos"] = arm.held
    tray = Station(
        "good",
        StationRole.GOOD_TRAY,
        "Good tray",
        Locator.TAG,
        "overhead",
        tag=3,
        pose=Pose(WORLD, 0.4, -0.1, 0.0, yaw=1.0),
    )
    skill = IkPlaceSkill(
        arm, kin, arm_joints, T_base_world=T_base_world(), clock=Clock()
    )
    ctx = CycleContext(Step.PLACE, station=tray)
    assert labels(skill, ctx, arm)[0] == "clear"
    status = run(skill, ctx)
    assert status.state is SkillState.DONE, status
    assert not arm.holding


def test_joint_limit_monitor_fires_when_a_joint_enters_the_band(
    kin, arm_joints
):
    arm = FakeArm(rate=10.0)
    q0 = arm_joints.to_radians(arm.joints)
    lower, upper = q0 - 1.0, q0 + 1.0
    pan = arm_joints.maps["shoulder_pan"]
    upper[0] = pan.to_rad(30.0) if pan.scale > 0 else q0[0] + 1.0
    lower[0] = pan.to_rad(30.0) if pan.scale < 0 else q0[0] - 1.0
    monitor = joint_limit_monitor(arm, arm_joints, lower, upper, 0.05)
    skill, ctx = FakeSkill("act"), CycleContext(Step.PICK)
    assert monitor(ctx, skill, 0.0) is None
    arm.send_targets({"shoulder_pan.pos": 40.0})
    reasons = [monitor(ctx, skill, 0.1 * (t + 1)) for t in range(10)]
    assert FailReason.JOINT_LIMIT in reasons


def test_joint_limit_monitor_ignores_a_start_near_the_limit(arm_joints):
    arm = FakeArm()
    q0 = arm_joints.to_radians(arm.joints)
    monitor = joint_limit_monitor(arm, arm_joints, q0 - 1.0, q0 + 0.01)
    ctx = CycleContext(Step.PICK)
    assert monitor(ctx, FakeSkill("act"), 0.0) is None
    assert monitor(ctx, FakeSkill("act"), 0.1) is None


def test_only_learned_skips_the_fallback():
    always = only_learned(lambda ctx, skill, elapsed: FailReason.STALL)
    ctx = CycleContext(Step.PICK)
    assert always(ctx, FakeSkill("act"), 0.0) is FailReason.STALL
    assert always(ctx, FakeSkill("ik", Strategy.IK), 0.0) is None


def test_pose_error_monitor_needs_consecutive_checks(kin):
    q = np.zeros(5)
    seen = kin.fk(q)
    seen[0, 3] += 0.05
    monitor = pose_error_monitor(
        lambda: seen, lambda: kin.fk(q), np.eye(4), tol=0.01, consecutive=3
    )
    ctx = CycleContext(Step.PICK)
    reasons = [monitor(ctx, FakeSkill("x"), 0.0) for _ in range(3)]
    assert reasons == [None, None, FailReason.POSE_ERROR]


def test_gripper_tag_pose_looks_at_most_every_period():
    T_world_cam = np.eye(4)
    T_world_cam[2, 3] = 1.0
    T_cam_tag = np.eye(4)
    T_cam_tag[0, 3] = 0.1
    looks = []

    def detect(frame):
        looks.append(frame)
        return {7: T_cam_tag}

    now = {"t": 0.0}
    pose = gripper_tag_pose(
        lambda: np.zeros((2, 2)),
        detect,
        7,
        lambda: T_world_cam,
        period_s=0.5,
        clock=lambda: now["t"],
    )
    first = pose()
    assert first is not None
    assert first[:3, 3] == pytest.approx([0.1, 0.0, 1.0])
    now["t"] = 0.2
    assert pose() is None
    now["t"] = 0.6
    assert pose() is not None
    assert len(looks) == 2


def test_teach_prints_toml():
    arm = FakeArm()
    arm.joints["elbow_flex.pos"] = 12.345
    arm.targets["elbow_flex.pos"] = 12.345
    out = teach(arm, "inspect")
    data = tomllib.loads(out)
    assert data["poses"]["inspect"]["elbow_flex"] == pytest.approx(12.35)
    assert arm.sent == 0
