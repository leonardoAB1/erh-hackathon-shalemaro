"""Hand-eye from the gripper tag, on synthetic frames only."""

import csv
import math

import numpy as np
import pytest

from shalemaro.perception import handeye
from shalemaro.perception.handeye_tag import (
    ARM_NAMES,
    CORNERS,
    JAW_LINK,
    STATE_COLUMNS,
    TagFit,
    TagFrames,
    corner_errors,
    link_poses,
    load_rows,
    project,
    still_mask,
    world_base,
)
from shalemaro.policy.kinematics import Kinematics

SIZE_M = 0.04
CAMERA = np.array([[607.0, 0.0, 312.8], [0.0, 606.0, 233.9], [0.0, 0.0, 1.0]])
FRAMES = 800
SEED = 3


def look_down_camera() -> np.ndarray:
    """T_cam_base of a camera about 0.85 m above and in front of the base,
    looking down at the table."""
    T_base_cam = np.eye(4)
    # camera z down onto the table, x along base -y
    T_base_cam[:3, :3] = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]]).T
    T_base_cam[:3, 3] = [0.25, 0.0, 0.85]
    return np.linalg.inv(T_base_cam)


def jaw_tag() -> np.ndarray:
    """A tag on the jaw's side, facing along the link's +x."""
    T = np.eye(4)
    T[:3, :3] = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]).T
    T[:3, 3] = [0.003, -0.05, 0.019]
    return T


def random_frames(kin: Kinematics, rng: np.random.Generator) -> np.ndarray:
    lower = np.maximum(kin.lower, -1.0)
    upper = np.minimum(kin.upper, 1.0)
    return rng.uniform(lower, upper, size=(FRAMES, len(kin.names)))


def test_still_mask_keeps_frames_without_motion() -> None:
    states = np.zeros((12, 5))
    states[6:, 0] = np.arange(6) * 5.0  # moving from frame 6 on
    episodes = np.zeros(12, dtype=np.int64)
    still = still_mask(states, episodes, window=3, max_step=1.0)
    assert still[1:5].all()
    assert not still[7:].any()


def test_still_mask_does_not_cross_episodes() -> None:
    states = np.r_[np.zeros((4, 5)), np.full((4, 5), 50.0)]
    episodes = np.r_[np.zeros(4), np.ones(4)].astype(np.int64)
    still = still_mask(states, episodes, window=3, max_step=1.0)
    # the jump between episodes is not motion
    assert still[2] and still[5]


def test_project_matches_a_single_pinhole_projection() -> None:
    T_cam_base = np.eye(4)
    T_cam_base[2, 3] = 1.0
    poses = np.eye(4)[None]
    pixels = project(T_cam_base, np.eye(4), poses, CAMERA, SIZE_M)
    half = SIZE_M / 2
    assert pixels.shape == (1, CORNERS, 2)
    assert pixels[0, 0, 0] == pytest.approx(CAMERA[0, 2] - CAMERA[0, 0] * half)
    assert pixels[0, 0, 1] == pytest.approx(CAMERA[1, 2] + CAMERA[1, 1] * half)


def test_load_rows_converts_and_keeps_still_frames(tmp_path) -> None:  # noqa: ANN001
    path = tmp_path / "rows.csv"
    header = ["episode", "frame", "tag"]
    header += [f"c{k}{a}" for k in range(CORNERS) for a in "uv"]
    header += list(STATE_COLUMNS)
    with path.open("w", newline="\n") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        for frame in range(8):
            moving = 10.0 * frame if frame >= 5 else 0.0
            state = [moving, 0, 0, 0, 0, 20.0]
            corners = [100 + k for k in range(2 * CORNERS)]
            writer.writerow([0, frame, 1, *corners, *state])
            writer.writerow([0, frame, 20, *corners, *state])

    def to_radians(robot: dict[str, float]) -> np.ndarray:
        return np.array([robot[f"{n}.pos"] for n in ARM_NAMES]) / 100

    frames = load_rows(path, to_radians, tag_id=20, reference_tag=1)
    assert len(frames) >= 2
    assert (frames.q[:, 0] == 0).all()
    assert frames.corners.shape[1:] == (CORNERS, 2)
    assert frames.q[0, -1] == pytest.approx(0.2)


def test_calibration_keeps_the_tag_pose(tmp_path) -> None:  # noqa: ANN001
    saved = handeye.Calibration(
        T_world_base=np.eye(4),
        world_source="gripper_tag",
        tag_link=JAW_LINK,
        T_link_tag=jaw_tag(),
        fit_median_px=2.5,
    )
    path = handeye.save(saved, tmp_path / "calibration.json")
    loaded = handeye.load(path)
    assert loaded.tag_link == JAW_LINK
    assert np.allclose(loaded.T_link_tag, jaw_tag())
    assert loaded.fit_median_px == pytest.approx(2.5)


def test_fit_recovers_the_camera_and_the_tag_on_the_jaw() -> None:
    pytest.importorskip("scipy")
    pytest.importorskip("cv2")
    from shalemaro.perception.handeye_tag import check_episodes, fit

    kin = Kinematics(tip=JAW_LINK)
    rng = np.random.default_rng(SEED)
    q = random_frames(kin, rng)
    poses = link_poses(kin, q)
    truth = TagFit(look_down_camera(), jaw_tag(), 0.0, 0.0, FRAMES)
    corners = project(truth.T_cam_base, truth.T_link_tag, poses, CAMERA, SIZE_M)
    # keep frames where the tag faces the camera and lies in the image
    T_cam_tag = truth.T_cam_base @ poses @ truth.T_link_tag
    facing = T_cam_tag[:, 2, 2] < -math.cos(math.radians(75))
    inside = (
        (corners[..., 0] > 0).all(1)
        & (corners[..., 0] < 640).all(1)
        & (corners[..., 1] > 0).all(1)
        & (corners[..., 1] < 480).all(1)
    )
    keep = np.where(facing & inside)[0]
    assert len(keep) >= 10
    noisy = corners[keep] + rng.normal(0.0, 0.5, corners[keep].shape)
    episodes = np.arange(len(keep)) % 3
    frames = TagFrames(q[keep], noisy, episodes.astype(np.int64))

    solved = fit(frames, kin, CAMERA, SIZE_M)

    assert solved.median_px < 1.5
    base_true = np.linalg.inv(truth.T_cam_base)[:3, 3]
    base_fit = np.linalg.inv(solved.T_cam_base)[:3, 3]
    assert np.linalg.norm(base_fit - base_true) < 0.005
    assert np.linalg.norm(solved.T_link_tag[:3, 3] - jaw_tag()[:3, 3]) < 0.005
    errors = corner_errors(solved, poses[keep], noisy, CAMERA, SIZE_M)
    assert np.median(errors) < 1.5
    checks = check_episodes(frames, kin, CAMERA, SIZE_M, solved)
    assert len(checks) == 3
    assert all(c.held_out_median_px < 2.0 for c in checks)


def test_world_base_puts_the_base_on_the_table() -> None:
    T_world_cam = np.linalg.inv(look_down_camera())  # world = base here
    T_world_base = world_base(T_world_cam, look_down_camera())
    assert np.allclose(T_world_base, np.eye(4))
