"""Tags, the black square and blocks on synthetic overhead images."""

import math

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from shalemaro.config import load  # noqa: E402
from shalemaro.contracts import Pose  # noqa: E402
from shalemaro.perception import handeye  # noqa: E402
from shalemaro.perception.blocks import find_blocks  # noqa: E402
from shalemaro.perception.frames import (  # noqa: E402
    apply,
    compose,
    invert,
    make_transform,
    pose_to_matrix,
)
from shalemaro.perception.intrinsics import Intrinsics  # noqa: E402
from shalemaro.perception.pick_area import (  # noqa: E402
    find_frame,
    locate_pick_area,
)
from shalemaro.perception.survey import (  # noqa: E402
    analyse_frame,
    draw_overlay,
    survey_frame,
)
from shalemaro.perception.tags import detect_tags  # noqa: E402

WIDTH, HEIGHT = 640, 480
K = Intrinsics(
    fx=600.0, fy=600.0, cx=320.0, cy=240.0, width=WIDTH, height=HEIGHT
)
CAMERA_HEIGHT_M = 0.6
TAG_SIZE_M = 0.05
MARKER_PX = 240
WHITE = 235
# Camera straight above the world origin, looking down: x right, y down
# in the image is world x, -y.
T_WORLD_CAM = make_transform(
    np.diag([1.0, -1.0, -1.0]), (0, 0, CAMERA_HEIGHT_M)
)
T_CAM_WORLD = invert(T_WORLD_CAM)
SQUARE_INNER_M = 0.10
SQUARE_OUTER_M = 0.13
SQUARE_CENTER = (-0.05, 0.08)
BGR = {"pink": (200, 130, 240), "lime": (40, 200, 170), "blue": (220, 140, 0)}


def project(points_world: np.ndarray) -> np.ndarray:
    cam = apply(T_CAM_WORLD, points_world)
    return np.column_stack(
        (
            K.fx * cam[:, 0] / cam[:, 2] + K.cx,
            K.fy * cam[:, 1] / cam[:, 2] + K.cy,
        )
    )


def blank() -> np.ndarray:
    return np.full((HEIGHT, WIDTH, 3), WHITE, np.uint8)


def paste_tag(image: np.ndarray, tag_id: int, T_world_tag: np.ndarray) -> None:
    dictionary = cv2.aruco.getPredefinedDictionary(
        cv2.aruco.DICT_APRILTAG_36h11
    )
    marker = cv2.aruco.generateImageMarker(dictionary, tag_id, MARKER_PX)
    half = TAG_SIZE_M / 2
    corners_tag = np.array(
        [[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]]
    )
    target = project(apply(T_world_tag, corners_tag)).astype(np.float32)
    # Pixel centres sit half a pixel inside the marker's outer edge.
    lo, hi = -0.5, MARKER_PX - 0.5
    source = np.float32([[lo, lo], [hi, lo], [hi, hi], [lo, hi]])
    homography = cv2.getPerspectiveTransform(source, target)
    warped = cv2.warpPerspective(
        marker, homography, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR
    )
    inside = cv2.warpPerspective(
        np.full_like(marker, 255), homography, (WIDTH, HEIGHT)
    )
    image[inside > 0] = warped[inside > 0][:, None]


def square_corners(size: float) -> np.ndarray:
    cx, cy = SQUARE_CENTER
    half = size / 2
    return np.array(
        [
            [cx - half, cy + half, 0],
            [cx + half, cy + half, 0],
            [cx + half, cy - half, 0],
            [cx - half, cy - half, 0],
        ]
    )


def draw_square(image: np.ndarray) -> np.ndarray:
    outer = np.round(project(square_corners(SQUARE_OUTER_M))).astype(np.int32)
    inner = np.round(project(square_corners(SQUARE_INNER_M))).astype(np.int32)
    cv2.fillPoly(image, [outer], (15, 15, 15))
    cv2.fillPoly(image, [inner], (WHITE, WHITE, WHITE))
    return project(square_corners(SQUARE_INNER_M))


def draw_brick(image, center, size, yaw, color) -> None:
    rect = ((center[0], center[1]), size, math.degrees(yaw))
    box = np.round(cv2.boxPoints(rect)).astype(np.int32)
    cv2.fillPoly(image, [box], BGR[color])


def test_tag_pose_recovered_from_a_warped_marker() -> None:
    image = blank()
    T_world_tag = compose(
        make_transform(None, (0.08, -0.04, 0.0)),
        pose_to_matrix(Pose("world", 0, 0, 0, yaw=0.6)),
    )
    # Tilt it a little so the pose is not trivially frontal.
    tilt = cv2.Rodrigues(np.array([0.25, 0.0, 0.0]))[0]
    T_world_tag = compose(T_world_tag, make_transform(tilt))
    paste_tag(image, 4, T_world_tag)
    found = detect_tags(image, K, size_m=TAG_SIZE_M)
    assert [t.id for t in found] == [4]
    truth = compose(T_CAM_WORLD, T_world_tag)
    # Detected corners sit a fraction of a pixel inside the edge: about
    # 0.5 % of range on a 50 px tag.
    assert np.allclose(found[0].T_cam_tag[:3, 3], truth[:3, 3], atol=0.005)
    assert np.allclose(found[0].T_cam_tag[:3, :3], truth[:3, :3], atol=0.05)
    assert found[0].reprojection_px < 1.0


def test_depth_rescales_a_wrong_tag_size() -> None:
    image = blank()
    paste_tag(image, 2, make_transform(None, (0.0, 0.0, 0.0)))
    depth = np.full((HEIGHT, WIDTH), int(CAMERA_HEIGHT_M * 1000), np.uint16)
    wrong_size = TAG_SIZE_M * 1.3
    plain = detect_tags(image, K, size_m=wrong_size)
    fixed = detect_tags(image, K, size_m=wrong_size, depth_mm=depth)
    assert plain[0].T_cam_tag[2, 3] == pytest.approx(0.78, abs=0.01)
    assert fixed[0].T_cam_tag[2, 3] == pytest.approx(CAMERA_HEIGHT_M, abs=0.002)
    assert fixed[0].depth_error_m == pytest.approx(0.18, abs=0.01)


def test_black_square_frame_gives_its_corners() -> None:
    image = blank()
    expected = draw_square(image)
    found = find_frame(image)
    assert found is not None
    inner, outer = found
    assert np.abs(inner - expected).max() < 3
    assert outer is not None
    area = locate_pick_area(image, K, T_world_cam=T_WORLD_CAM)
    assert area.pose.x == pytest.approx(SQUARE_CENTER[0], abs=0.003)
    assert area.pose.y == pytest.approx(SQUARE_CENTER[1], abs=0.003)
    assert area.plane_z == pytest.approx(0.0, abs=1e-6)
    assert area.contains_world(*SQUARE_CENTER)
    assert not area.contains_world(0.2, 0.2)


def test_colored_blocks_are_classified_and_placed() -> None:
    image = blank()
    corners = draw_square(image)
    cx, cy = corners.mean(axis=0)
    draw_brick(image, (cx - 20, cy - 15), (32, 16), 0.0, "pink")
    draw_brick(image, (cx + 20, cy + 15), (16, 16), 0.0, "blue")
    draw_brick(image, (cx + 20, cy - 18), (16, 32), 0.0, "lime")
    area = locate_pick_area(image, K, T_world_cam=T_WORLD_CAM)
    found = find_blocks(image, area, K, T_world_cam=T_WORLD_CAM)
    assert sorted(b.brick for b in found) == [
        "blue_short",
        "green_long",
        "pink_long",
    ]
    pink = next(b for b in found if b.brick == "pink_long")
    assert pink.source == "color"
    blue = next(b for b in found if b.brick == "blue_short")
    assert blue.block(0).color == "blue"
    assert blue.block(0).brick is None
    assert pink.pose.z == pytest.approx(0.0, abs=1e-6)
    # 32 px along image x is world x: yaw 0 (or pi, folded to 0).
    assert abs(pink.pose.yaw) < 0.1


def test_depth_blocks_split_touching_colors() -> None:
    image = blank()
    corners = draw_square(image)
    cx, cy = corners.mean(axis=0)
    draw_brick(image, (cx - 8, cy), (16, 32), 0.0, "pink")
    draw_brick(image, (cx + 8, cy), (16, 32), 0.0, "blue")
    table_mm = int(CAMERA_HEIGHT_M * 1000)
    depth = np.full((HEIGHT, WIDTH), table_mm, np.uint16)
    depth[int(cy) - 16 : int(cy) + 16, int(cx) - 16 : int(cx) + 16] = (
        table_mm - 20
    )
    area = locate_pick_area(image, K, depth_mm=depth, T_world_cam=T_WORLD_CAM)
    found = find_blocks(image, area, K, depth_mm=depth, T_world_cam=T_WORLD_CAM)
    assert sorted(b.color for b in found) == ["blue", "pink"]
    assert all(b.source == "depth" for b in found)
    assert all(b.pose.z == pytest.approx(0.02, abs=0.003) for b in found)


@pytest.mark.parametrize("use_depth", [False, True])
def test_ambiguous_candidate_keeps_pose_without_a_brick_id(
    use_depth: bool,
) -> None:
    image = blank()
    corners = draw_square(image)
    cx, cy = corners.mean(axis=0).astype(int)
    # Saturated, but nearly equidistant from the red and yellow references.
    hsv = np.array([[[12, 255, 200]]], np.uint8)
    color = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    region = np.s_[cy - 8 : cy + 8, cx - 16 : cx + 16]
    image[region] = color
    depth = None
    if use_depth:
        table = int(CAMERA_HEIGHT_M * 1000)
        depth = np.full((HEIGHT, WIDTH), table, np.uint16)
        depth[region] = table - 20
    area = locate_pick_area(image, K, depth_mm=depth, T_world_cam=T_WORLD_CAM)
    (candidate,) = find_blocks(
        image, area, K, depth_mm=depth, T_world_cam=T_WORLD_CAM
    )
    assert candidate.source == ("depth" if use_depth else "color")
    assert candidate.color == "unknown"
    assert candidate.brick is None
    block = candidate.block(0)
    assert block is not None
    assert block.color == "unknown"
    assert block.brick is None


def test_survey_reports_tray_tags_area_and_blocks_in_world() -> None:
    config = load()
    config.raw["pick_area"] = {}
    config.tag_size_m = TAG_SIZE_M
    good = next(s for s in config.stations if s.id == "good")
    image = blank()
    corners = draw_square(image)
    cx, cy = corners.mean(axis=0)
    draw_brick(image, (cx, cy), (32, 16), 0.0, "pink")
    tray = Pose("world", 0.12, -0.1, 0.0, yaw=0.5)
    paste_tag(image, good.tag, pose_to_matrix(tray))
    depth = np.full((HEIGHT, WIDTH), int(CAMERA_HEIGHT_M * 1000), np.uint16)
    result = analyse_frame(image, depth, K, config)
    assert result.world_source == "pick_area"
    # World sits on the first interior corner (image top left here, no
    # base_px): scene (-0.1, 0.13), x and y along the scene's.
    origin_x = SQUARE_CENTER[0] - SQUARE_INNER_M / 2
    origin_y = SQUARE_CENTER[1] + SQUARE_INNER_M / 2
    survey = result.survey
    assert list(survey.tags) == [good.tag]
    seen = survey.tags[good.tag]
    assert (seen.x, seen.y, seen.z) == (
        pytest.approx(0.12 - origin_x, abs=0.004),
        pytest.approx(-0.1 - origin_y, abs=0.004),
        pytest.approx(0.0, abs=0.003),
    )
    assert seen.yaw == pytest.approx(0.5, abs=0.03)
    assert survey.pick_area.x == pytest.approx(SQUARE_INNER_M / 2, abs=0.004)
    assert survey.pick_area.y == pytest.approx(-SQUARE_INNER_M / 2, abs=0.004)
    assert survey.pick_area.yaw == pytest.approx(0.0, abs=0.02)
    assert [b.brick for b in survey.blocks] == ["pink_long"]
    assert [b.color for b in survey.blocks] == ["pink"]
    assert survey_frame(image, depth, K, config) == survey
    overlay = draw_overlay(image, result)
    assert overlay.shape == image.shape
    assert not np.array_equal(overlay, image)


def test_mock_overhead_stream_renders_identified_colour(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from shalemaro.hmi.fake import survey_preview
    from shalemaro.hmi.server import jpeg_frame
    from shalemaro.perception.cameras import (
        OVERHEAD,
        add_overlay,
        remove_overlay,
    )

    image = blank()
    cx, cy = draw_square(image).mean(axis=0)
    draw_brick(image, (cx, cy), (32, 16), 0.0, "pink")

    class Camera:
        name = OVERHEAD
        fps = 30.0

        def latest(self) -> np.ndarray:
            return image

    config = load()
    config.raw["pick_area"] = {}
    overlay = survey_preview(config)
    put_text = cv2.putText
    labels: list[str] = []

    def record_label(frame: np.ndarray, text: str, *args: object) -> None:
        labels.append(text)
        put_text(frame, text, *args)

    monkeypatch.setattr(cv2, "putText", record_label)
    add_overlay(OVERHEAD, overlay)
    try:
        assert jpeg_frame(OVERHEAD, Camera()).startswith(b"\xff\xd8")
    finally:
        remove_overlay(OVERHEAD, overlay)
    assert "pink (pink_long)" in labels


def test_survey_falls_back_to_the_saved_camera_pose() -> None:
    config = load()
    config.raw["pick_area"] = {}
    image = blank()
    draw_square(image)
    calibration = handeye.with_camera(None, "overhead", T_WORLD_CAM)
    result = analyse_frame(image, None, K, config, calibration)
    assert result.world_source == "calibration"
    assert result.pick_area.pose.x == pytest.approx(SQUARE_CENTER[0], abs=0.003)
    bare = analyse_frame(image, None, K, config)
    assert bare.world_source == "camera"
    assert bare.frame == "cam_overhead"


def test_base_px_picks_the_origin_corner_and_corner_hand_eye() -> None:
    image = blank()
    expected = draw_square(image)
    bottom_left = expected[3]
    area = locate_pick_area(
        image,
        K,
        T_world_cam=T_WORLD_CAM,
        config={"base_px": (bottom_left + (-30, 20)).tolist()},
    )
    assert np.abs(area.corners_px[0] - bottom_left).max() < 3
    # Tip touched at each corner, in a base frame turned and shifted.
    T_world_base = make_transform(
        cv2.Rodrigues(np.array([0, 0, 0.7]))[0], (0.3, -0.2, 0.01)
    )
    tips = apply(invert(T_world_base), area.corners_world)
    result = handeye.calibrate_from_corners(tips, area.corners_world)
    assert np.allclose(result.T_world_base, T_world_base, atol=1e-6)
    assert result.world_source == "tape_corners"
