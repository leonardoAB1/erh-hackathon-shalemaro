import math

import numpy as np
import pytest

from shalemaro.policy.joints import ArmJoints, JointMap, load_pose
from shalemaro.policy.kinematics import (
    ARM_JOINTS,
    IK_ORIENT_TOL_RAD,
    IK_POS_TOL_M,
    JAW_AXIS,
    Kinematics,
    chain,
    parse_urdf,
)

# Gripper frame at all joints zero (arm stretched forward, level),
# computed from the vendored URDF.
ZERO_TIP_M = (0.3914, 0.0, 0.2265)
ZERO_TOL_M = 1e-3
TRIALS = 25
SEED = 7
LIMIT_SHRINK = 0.85


@pytest.fixture(scope="module")
def kin() -> Kinematics:
    return Kinematics()


def test_urdf_parses_into_the_arm_chain():
    joints = parse_urdf()
    assert set(ARM_JOINTS) <= set(joints)
    names = [j.name for j in chain(joints) if j.kind != "fixed"]
    assert names == list(ARM_JOINTS)
    assert joints["shoulder_pan"].lower < 0 < joints["shoulder_pan"].upper


def test_fk_at_zero_is_known(kin):
    pose = kin.fk(np.zeros(len(ARM_JOINTS)))
    assert np.allclose(pose[:3, 3], ZERO_TIP_M, atol=ZERO_TOL_M)
    # Jaws point forward along base x.
    assert pose[0, 2] == pytest.approx(1.0, abs=ZERO_TOL_M)
    assert np.allclose(pose[:3, :3] @ pose[:3, :3].T, np.eye(3))


def test_ik_round_trip_on_random_poses(kin):
    rng = np.random.default_rng(SEED)
    for _ in range(TRIALS):
        q = rng.uniform(kin.lower * LIMIT_SHRINK, kin.upper * LIMIT_SHRINK)
        target = kin.fk(q)
        sol = kin.solve(target)
        assert sol is not None
        assert sol.pos_error_m <= IK_POS_TOL_M
        assert sol.orient_error_rad <= IK_ORIENT_TOL_RAD
        reached = kin.fk(sol.q)
        assert np.linalg.norm(reached[:3, 3] - target[:3, 3]) <= IK_POS_TOL_M


def test_top_down_points_down_with_the_yaw(kin):
    rng = np.random.default_rng(SEED)
    for _ in range(TRIALS):
        point = np.array(
            [rng.uniform(0.15, 0.27), rng.uniform(-0.12, 0.12), 0.02]
        )
        yaw = rng.uniform(-math.pi, math.pi)
        sol = kin.solve_top_down(point, yaw)
        assert sol is not None
        pose = kin.fk(sol.q)
        assert np.linalg.norm(pose[:3, 3] - point) <= IK_POS_TOL_M
        assert pose[2, 2] < -math.cos(IK_ORIENT_TOL_RAD)
        jaw = pose[:3, JAW_AXIS]
        # Either jaw direction is the same grasp.
        cross = abs(jaw[0] * math.sin(yaw) - jaw[1] * math.cos(yaw))
        assert cross < math.sin(IK_ORIENT_TOL_RAD) * 2


def test_ik_respects_joint_limits(kin):
    rng = np.random.default_rng(SEED)
    for _ in range(TRIALS):
        point = np.array([rng.uniform(0.1, 0.3), rng.uniform(-0.2, 0.2), 0.03])
        sol = kin.solve_top_down(point, rng.uniform(-math.pi, math.pi))
        if sol is not None:
            assert kin.within_limits(sol.q)


def test_ik_returns_none_out_of_reach(kin):
    assert kin.solve_top_down(np.array([1.0, 0.0, 0.0]), 0.0) is None


def test_joint_map_round_trips():
    for gripper in (False, True):
        m = JointMap.from_calibration(730, 3423, sign=-1, gripper=gripper)
        for value in (-100.0, -12.5, 0.0, 37.0, 100.0):
            assert m.to_robot(m.to_rad(value)) == pytest.approx(value)


def test_normalized_ends_span_the_calibrated_range():
    m = JointMap.from_calibration(1000, 3000)
    ticks = (3000 - 1000) * 2 * math.pi / 4096
    assert m.to_rad(100) - m.to_rad(-100) == pytest.approx(ticks)


def test_degrees_unit_is_one_degree_per_unit():
    m = JointMap.from_calibration(1000, 3000, unit="degrees")
    assert m.to_rad(90) - m.to_rad(0) == pytest.approx(math.pi / 2)


def test_arm_joints_round_trip_from_config():
    import tomllib

    from shalemaro.config import DEFAULT_CONFIG

    data = tomllib.loads(DEFAULT_CONFIG.read_text())
    arm = ArmJoints.from_config(data["arm"])
    q = np.array([0.1, -0.4, 0.5, 1.2, -0.3])
    robot = arm.to_robot(q)
    assert set(robot) == {j + ".pos" for j in ARM_JOINTS}
    assert np.allclose(arm.to_radians(robot), q)


def test_placeholder_pose_is_refused():
    data = {"poses": {"home": {"placeholder": True, "gripper": 1.0}}}
    with pytest.raises(ValueError):
        load_pose(data, "home")
    data["poses"]["home"]["placeholder"] = False
    assert load_pose(data, "home") == {"gripper.pos": 1.0}
