import math

import numpy as np
import pytest

from shalemaro.contracts import Pose
from shalemaro.perception import handeye
from shalemaro.perception.blocks import brick_type, classify_color
from shalemaro.perception.frames import (
    apply,
    compose,
    invert,
    kabsch,
    make_transform,
    matrix_to_pose,
    pose_to_matrix,
    residuals,
    rot_z,
    yaw_of,
)
from shalemaro.perception.pick_area import order_corners, point_in_polygon

SEED = 7
NOISE_M = 0.001


def random_transform(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    w, x, y, z = q / np.linalg.norm(q)
    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    return make_transform(rotation, rng.uniform(-0.5, 0.5, 3))


def test_invert_and_compose_round_trip() -> None:
    rng = np.random.default_rng(SEED)
    T_a_b = random_transform(rng)
    T_b_c = random_transform(rng)
    T_a_c = compose(T_a_b, T_b_c)
    point = np.array([0.1, -0.2, 0.3])
    assert np.allclose(apply(T_a_c, point), apply(T_a_b, apply(T_b_c, point)))
    assert np.allclose(compose(T_a_b, invert(T_a_b)), np.eye(4))


def test_pose_matrix_round_trip() -> None:
    pose = Pose("world", 0.1, -0.2, 0.03, yaw=1.2)
    back = matrix_to_pose(pose_to_matrix(pose), "world")
    assert back.x == pytest.approx(0.1)
    assert back.z == pytest.approx(0.03)
    assert back.yaw == pytest.approx(1.2)
    assert yaw_of(make_transform(rot_z(-2.0))) == pytest.approx(-2.0)


def test_kabsch_recovers_transform_with_noise() -> None:
    rng = np.random.default_rng(SEED)
    truth = random_transform(rng)
    src = rng.uniform(-0.3, 0.3, (20, 3))
    dst = apply(truth, src) + rng.normal(0, NOISE_M, (20, 3))
    found = kabsch(src, dst)
    assert np.allclose(found[:3, :3], truth[:3, :3], atol=0.01)
    assert np.allclose(found[:3, 3], truth[:3, 3], atol=0.002)
    assert np.linalg.det(found[:3, :3]) == pytest.approx(1.0)
    assert residuals(found, src, dst).max() < 5 * NOISE_M


def test_kabsch_never_returns_a_reflection() -> None:
    src = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    mirrored = src * np.array([1, 1, -1])
    found = kabsch(src, mirrored)
    assert np.linalg.det(found[:3, :3]) == pytest.approx(1.0)


def test_kabsch_rejects_collinear_points() -> None:
    line = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0.0]])
    with pytest.raises(ValueError):
        kabsch(line, line)


def test_hand_eye_recovers_world_base(tmp_path, monkeypatch) -> None:
    rng = np.random.default_rng(SEED)
    T_world_base = make_transform(rot_z(0.4), (0.25, -0.1, 0.0))
    gripper_in_base = rng.uniform((0.1, -0.2, 0.0), (0.3, 0.2, 0.2), (10, 3))
    seen_in_world = apply(T_world_base, gripper_in_base)
    seen_in_world += rng.normal(0, NOISE_M, seen_in_world.shape)
    result = handeye.calibrate(gripper_in_base, seen_in_world)
    assert np.allclose(result.T_world_base, T_world_base, atol=0.005)
    assert result.rms_m < 3 * NOISE_M
    monkeypatch.setenv(handeye.DATA_DIR_ENV, str(tmp_path))
    path = handeye.save(result)
    assert path == tmp_path / handeye.CALIBRATION_FILE
    loaded = handeye.load()
    assert np.allclose(loaded.T_world_base, result.T_world_base)
    assert loaded.pairs == 10


def test_hand_eye_needs_enough_pairs() -> None:
    with pytest.raises(ValueError):
        handeye.solve_hand_eye(np.zeros((3, 3)), np.zeros((3, 3)))


def test_point_in_polygon_and_corner_order() -> None:
    square = order_corners([[10, 10], [0, 10], [10, 0], [0, 0]])
    assert square.tolist() == [[0, 0], [10, 0], [10, 10], [0, 10]]
    assert point_in_polygon(square, (5, 5))
    assert not point_in_polygon(square, (15, 5))


@pytest.mark.parametrize(
    ("hue", "sat", "length", "brick"),
    [
        (163, 110, "long", "pink_long"),
        (38, 195, "long", "green_long"),
        (77, 238, "short", "green_short"),
        (96, 250, "long", "baby_blue_long"),
        (102, 255, "short", "blue_short"),
        (2, 220, "short", "red_short"),
        (178, 210, "long", "red_long"),
        (26, 210, "short", "yellow_short"),
    ],
)
def test_color_and_length_name_the_brick(
    hue: float, sat: float, length: str, brick: str
) -> None:
    assert brick_type(classify_color(hue, sat), length) == brick


def test_yaw_is_about_z() -> None:
    assert yaw_of(make_transform(rot_z(math.pi / 3))) == pytest.approx(
        math.pi / 3
    )
