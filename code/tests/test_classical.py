import numpy as np
import pytest

from shalemaro.classical.instruction import parse_instruction
from shalemaro.classical.motion import min_jerk, move_duration
from shalemaro.classical.pick_map import (
    PickMap,
    Sample,
    convex_hull,
    point_in_polygon,
    unwrap_to,
)

ROLL = 4


def joints(pan: float, roll: float = 0.0) -> list[float]:
    return [pan, -20.0, 30.0, 60.0, roll, 0.0]


def grid_map() -> PickMap:
    """Pan grows with u; every sample taught at yaw 0."""
    pm = PickMap()
    for u in (100.0, 300.0):
        for v in (100.0, 300.0):
            pm.samples.append(
                Sample((u, v), 0.0, joints(u / 10), joints(u / 10))
            )
    return pm


def test_predict_reproduces_samples_and_interpolates() -> None:
    pm = grid_map()
    _, grasp = pm.predict((100.0, 100.0), 0.0)
    assert grasp[0] == pytest.approx(10.0, abs=0.05)
    _, mid = pm.predict((200.0, 200.0), 0.0)
    assert mid[0] == pytest.approx(20.0, abs=0.05)


def test_roll_follows_brick_yaw_and_folds_by_symmetry() -> None:
    pm = grid_map()
    _, g = pm.predict((200.0, 200.0), 30.0)
    assert g[ROLL] == pytest.approx(30.0, abs=0.1)
    # A long brick at 170 is the same as at -10: turn the short way.
    _, g = pm.predict((200.0, 200.0), 170.0)
    assert g[ROLL] == pytest.approx(-10.0, abs=0.1)
    # A square brick repeats every 90 degrees.
    _, g = pm.predict((200.0, 200.0), 80.0, square=True)
    assert g[ROLL] == pytest.approx(-10.0, abs=0.1)
    pm.roll_sign = -1.0
    _, g = pm.predict((200.0, 200.0), 30.0)
    assert g[ROLL] == pytest.approx(-30.0, abs=0.1)


def test_inside_taught_area() -> None:
    pm = grid_map()
    assert pm.inside((200.0, 200.0))
    assert not pm.inside((400.0, 200.0))


def test_map_round_trips(tmp_path) -> None:
    pm = grid_map()
    pm.poses["home"] = joints(0)
    path = tmp_path / "map.json"
    pm.save(path)
    back = PickMap.load(path)
    assert back.poses == pm.poses
    assert len(back.samples) == len(pm.samples)


def test_too_few_samples() -> None:
    with pytest.raises(ValueError):
        PickMap().predict((0.0, 0.0), 0.0)


def test_hull_helpers() -> None:
    hull = convex_hull(np.array([[0, 0], [2, 0], [2, 2], [0, 2], [1, 1]]))
    assert len(hull) == 4
    assert point_in_polygon(np.array([1.0, 1.0]), hull)
    assert not point_in_polygon(np.array([3.0, 1.0]), hull)


def test_unwrap_to() -> None:
    out = unwrap_to(np.array([170.0, -170.0]), 0.0, 180.0)
    np.testing.assert_allclose(out, [-10.0, 10.0])


def test_min_jerk_ends_exactly_and_starts_slow() -> None:
    q0, q1 = np.zeros(6), np.ones(6) * 10
    path = min_jerk(q0, q1, 30)
    np.testing.assert_allclose(path[-1], q1)
    assert path[0, 0] < 0.01 * 10
    assert np.all(np.diff(path[:, 0]) >= 0)


def test_move_duration_ignores_gripper() -> None:
    q0 = np.zeros(6)
    q1 = np.array([0, 0, 0, 0, 0, 100.0])
    assert move_duration(q0, q1) == pytest.approx(0.6)
    q1 = np.array([60.0, 0, 0, 0, 0, 0])
    assert move_duration(q0, q1, speed_dps=30.0) == pytest.approx(2.0)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("pick the pink brick and put it in the green bin", ("pink", "green")),
        ("put the blue one into red", ("blue", "red")),
        ("pick the light blue brick", ("blue", None)),
        ("green brick to the red bowl", ("green", "red")),
    ],
)
def test_parse_instruction(text: str, expected: tuple) -> None:
    assert parse_instruction(text, ["green", "red"]) == expected


def synthetic_scene() -> tuple[np.ndarray, np.ndarray]:
    """Grey table on a tilted plane with one pink and one blue brick."""
    h, w = 240, 320
    v, u = np.mgrid[0:h, 0:w]
    depth = (700 + 0.3 * v).astype(np.float64)
    rgb = np.full((h, w, 3), 200, np.uint8)
    depth[50:70, 60:110] -= 20  # pink, long side along u
    rgb[50:70, 60:110] = (230, 100, 180)
    depth[150:180, 200:220] -= 20  # blue, long side along v
    rgb[150:180, 200:220] = (30, 140, 230)
    return rgb, depth.astype(np.uint16)


def test_detects_bricks_with_colour_and_yaw() -> None:
    pytest.importorskip("cv2")
    from shalemaro.classical.detect import detect_bricks

    rgb, depth = synthetic_scene()
    bricks = {b.color: b for b in detect_bricks(rgb, depth)}
    assert set(bricks) == {"pink", "blue"}
    pink, blue = bricks["pink"], bricks["blue"]
    assert pink.center == pytest.approx((84.5, 59.5), abs=1.5)
    assert abs(pink.yaw_deg) < 5 or abs(abs(pink.yaw_deg) - 180) < 5
    assert abs(abs(blue.yaw_deg) - 90) < 5
    assert pink.height_mm == pytest.approx(20, abs=3)
    assert not pink.is_square


def test_workspace_mask_drops_outside_bricks() -> None:
    pytest.importorskip("cv2")
    from shalemaro.classical.detect import detect_bricks

    rgb, depth = synthetic_scene()
    inside = np.zeros(depth.shape, bool)
    inside[:120] = True
    bricks = detect_bricks(rgb, depth, inside)
    assert [b.color for b in bricks] == ["pink"]
