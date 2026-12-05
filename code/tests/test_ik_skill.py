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
from shalemaro.policy.monitors import pose_error_monitor, stall_monitor
from shalemaro.policy.teach import teach
from shalemaro.skills import (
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


def test_teach_prints_toml():
    arm = FakeArm()
    arm.joints["elbow_flex.pos"] = 12.345
    arm.targets["elbow_flex.pos"] = 12.345
    out = teach(arm, "inspect")
    data = tomllib.loads(out)
    assert data["poses"]["inspect"]["elbow_flex"] == pytest.approx(12.35)
    assert arm.sent == 0
