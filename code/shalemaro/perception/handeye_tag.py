"""Hand-eye from the gripper AprilTag in recorded episodes.

The tag on the moving jaw is seen by the overhead camera while the
follower's joints are recorded. For still frames, the model

    corners_px = K * T_cam_base * FK_jaw(q) * T_jaw_tag * corner_tag

is fitted to the detected corner pixels for the two unknown transforms,
``T_cam_base`` and ``T_jaw_tag`` (where the sticker sits on the jaw). FK
depends only on the recorded joints, so it is computed once per frame and
every solver step is one batched numpy product. No arm motion is needed.

``T_world_base`` then follows from the overhead camera pose in world (the
taped square, from a survey with depth): ``T_world_cam @ T_cam_base``.

Steps, run on the station::

    python -m shalemaro.perception.handeye_tag extract <dataset> rows.csv
    python -m shalemaro.perception.handeye_tag fit rows.csv --check
    python -m shalemaro.perception.handeye_tag fit rows.csv \\
        --color overhead.jpg --depth depth.npz --save

``--check`` refits with each episode left out and reports the error on
the episode it did not see: the result is only trusted when those stay
close to the fitted error and the base hardly moves.
"""

import argparse
import csv
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from shalemaro.config import CellConfig
from shalemaro.perception.frames import Transform, invert
from shalemaro.perception.tags import tag_object_points

JAW_LINK = "moving_jaw_so101_v1_link"
"""The link the tag is fitted to: the moving jaw, so the gripper opening
is part of the model."""
ARM_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
STATE_COLUMNS = ("pan", "lift", "elbow", "wflex", "wroll", "grip")
CORNERS = 4
OVERHEAD_VIDEO = "overhead cam"

STILL_WINDOW = 5
"""Frames over which the joints must stay still (centred)."""
STILL_MAX_STEP = 1.0
"""Largest per-frame joint change, in robot units, that counts as
still: no motion blur and no video-to-joint timing skew."""
HUBER_PX = 2.0
"""Residuals above this many pixels count linearly: a few bad
detections do not pull the fit."""
START_EVALS = 80
FINAL_EVALS = 400
TURNS = 4
"""In-plane quarter turns tried for the tag's start orientation."""
START_OFFSET_M = (0.0, -0.05, 0.02)
"""Start for the tag centre in the jaw link: on the jaw, below the
pivot."""
CHECK_SUBSAMPLE = 2
"""Every n-th training frame in the leave-one-out refits, for speed."""


@dataclass
class TagFrames:
    """Still frames with the gripper tag: joints in URDF radians (arm and
    gripper), the 4 detected corners and the episode of each."""

    q: NDArray[np.float64]
    corners: NDArray[np.float64]
    episode: NDArray[np.int64]

    def __len__(self) -> int:
        return len(self.q)

    def subset(self, index: NDArray[np.int64]) -> "TagFrames":
        return TagFrames(
            self.q[index], self.corners[index], self.episode[index]
        )


@dataclass
class TagFit:
    T_cam_base: Transform
    T_link_tag: Transform
    median_px: float
    p90_px: float
    frames: int


@dataclass
class EpisodeCheck:
    episode: int
    frames: int
    train_median_px: float
    held_out_median_px: float
    held_out_p90_px: float
    base_shift_m: float


def still_mask(
    states: NDArray[np.float64],
    episodes: NDArray[np.int64],
    window: int = STILL_WINDOW,
    max_step: float = STILL_MAX_STEP,
) -> NDArray[np.bool_]:
    """True where no joint moved more than ``max_step`` per frame within
    ``window`` frames around it, in the same episode. ``states`` holds
    consecutive frames per episode."""
    step = np.full(len(states), np.inf)
    same = episodes[1:] == episodes[:-1]
    diffs = np.abs(np.diff(states, axis=0)).max(axis=1)
    step[1:][same] = diffs[same]
    half = window // 2
    still = np.zeros(len(states), dtype=bool)
    for i in range(len(states)):
        lo, hi = max(0, i - half), min(len(states), i + half + 1)
        near = episodes[lo:hi] == episodes[i]
        # the first frame of an episode has no step; ignore it
        steps = step[lo:hi][near]
        steps = steps[np.isfinite(steps)]
        still[i] = steps.size > 0 and steps.max() < max_step
    return still


def load_rows(
    path: Path,
    to_radians,  # noqa: ANN001 - (robot values by name) -> radians
    tag_id: int,
    reference_tag: int | None = None,
    max_step: float = STILL_MAX_STEP,
) -> TagFrames:
    """Still frames of ``tag_id`` from an ``extract`` table.

    Stillness comes from the joints of every frame. A frame's joints are
    carried by each tag detected in it, so ``reference_tag`` (a tag that
    is always seen, such as a plate tag) gives the full joint stream; by
    default the gripper tag's own frames are used.
    """
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    corner_cols = [f"c{k}{a}" for k in range(CORNERS) for a in "uv"]
    stream_tag = tag_id if reference_tag is None else reference_tag
    stream = {}
    for row in rows:
        if int(row["tag"]) == stream_tag:
            key = (int(row["episode"]), int(row["frame"]))
            stream[key] = [float(row[c]) for c in STATE_COLUMNS[:-1]]
    keys = sorted(stream)
    states = np.array([stream[k] for k in keys])
    episodes = np.array([k[0] for k in keys], dtype=np.int64)
    still = dict(
        zip(keys, still_mask(states, episodes, max_step=max_step), strict=True)
    )
    q, corners, episode = [], [], []
    for row in rows:
        key = (int(row["episode"]), int(row["frame"]))
        if int(row["tag"]) != tag_id or not still.get(key, False):
            continue
        robot = {
            f"{name}.pos": float(row[col])
            for name, col in zip(ARM_NAMES, STATE_COLUMNS, strict=True)
        }
        q.append(to_radians(robot))
        corners.append([float(row[c]) for c in corner_cols])
        episode.append(key[0])
    return TagFrames(
        np.array(q, dtype=float).reshape(-1, len(ARM_NAMES)),
        np.array(corners, dtype=float).reshape(-1, CORNERS, 2),
        np.array(episode, dtype=np.int64),
    )


def _rotvec_matrix(rotvec: NDArray[np.float64]) -> NDArray[np.float64]:
    angle = float(np.linalg.norm(rotvec))
    if angle < 1e-12:
        return np.eye(3)
    k = rotvec / angle
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * kx + (1 - math.cos(angle)) * kx @ kx


def _matrix_rotvec(rot: NDArray[np.float64]) -> NDArray[np.float64]:
    cos = np.clip((np.trace(rot) - 1) / 2, -1.0, 1.0)
    angle = math.acos(cos)
    if angle < 1e-9:
        return np.zeros(3)
    if math.pi - angle < 1e-6:
        # near a half turn: axis from the symmetric part
        axis = np.sqrt(np.clip((np.diag(rot) + 1) / 2, 0, None))
        signs = (
            np.sign(rot[2, 1] - rot[1, 2]),
            np.sign(rot[0, 2] - rot[2, 0]),
            np.sign(rot[1, 0] - rot[0, 1]),
        )
        axis = axis * np.where(np.array(signs) == 0, 1, signs)
        return axis / np.linalg.norm(axis) * angle
    axis = np.array(
        [rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]]
    ) / (2 * math.sin(angle))
    return axis * angle


def _transform(params: NDArray[np.float64]) -> Transform:
    out = np.eye(4)
    out[:3, :3] = _rotvec_matrix(params[:3])
    out[:3, 3] = params[3:6]
    return out


def _params(transform: Transform) -> NDArray[np.float64]:
    return np.r_[_matrix_rotvec(transform[:3, :3]), transform[:3, 3]]


def link_poses(kinematics, q: NDArray[np.float64]) -> NDArray[np.float64]:  # noqa: ANN001
    """FK of the tag link for every frame, (N, 4, 4)."""
    return np.array([kinematics.fk(row) for row in q])


def project(
    T_cam_base: Transform,
    T_link_tag: Transform,
    poses: NDArray[np.float64],
    camera: NDArray[np.float64],
    size_m: float,
) -> NDArray[np.float64]:
    """Corner pixels (N, 4, 2) for link poses (N, 4, 4) in base."""
    T_cam_tag = np.einsum("ij,njk,kl->nil", T_cam_base, poses, T_link_tag)
    corners = tag_object_points(size_m)
    points = (
        np.einsum("nij,kj->nki", T_cam_tag[:, :3, :3], corners)
        + T_cam_tag[:, None, :3, 3]
    )
    pixels = points @ camera.T
    return pixels[..., :2] / pixels[..., 2:]


def corner_errors(
    fit: TagFit,
    poses: NDArray[np.float64],
    corners: NDArray[np.float64],
    camera: NDArray[np.float64],
    size_m: float,
) -> NDArray[np.float64]:
    """Mean corner error per frame, in pixels."""
    seen = project(fit.T_cam_base, fit.T_link_tag, poses, camera, size_m)
    return np.linalg.norm(seen - corners, axis=2).mean(axis=1)


def _solve(  # noqa: ANN202
    x0: NDArray[np.float64],
    poses: NDArray[np.float64],
    corners: NDArray[np.float64],
    camera: NDArray[np.float64],
    size_m: float,
    evals: int,
):
    from scipy.optimize import least_squares

    def residuals(x: NDArray[np.float64]) -> NDArray[np.float64]:
        seen = project(
            _transform(x[:6]), _transform(x[6:]), poses, camera, size_m
        )
        return (seen - corners).ravel()

    return least_squares(
        residuals, x0, loss="huber", f_scale=HUBER_PX, max_nfev=evals
    )


def _facings() -> list[NDArray[np.float64]]:
    """Rotations whose z (the tag's normal) points along each of the
    link's six axis directions."""
    out = []
    for axis in range(3):
        for sign in (1.0, -1.0):
            z = np.zeros(3)
            z[axis] = sign
            helper = np.eye(3)[(axis + 1) % 3]
            x = np.cross(helper, z)
            out.append(np.column_stack([x, np.cross(z, x), z]))
    return out


def _starts(
    frames: TagFrames,
    poses: NDArray[np.float64],
    camera: NDArray[np.float64],
    size_m: float,
) -> list[NDArray[np.float64]]:
    """Starting points: the tag facing along each axis of the link, in
    each quarter turn, with T_cam_base from one frame's PnP."""
    import cv2

    _, rotvec, tvec = cv2.solvePnP(
        tag_object_points(size_m),
        frames.corners[0],
        camera,
        None,
        flags=cv2.SOLVEPNP_IPPE_SQUARE,
    )
    T_cam_tag = np.eye(4)
    T_cam_tag[:3, :3] = cv2.Rodrigues(rotvec)[0]
    T_cam_tag[:3, 3] = tvec.ravel()
    starts = []
    for base in _facings():
        for turn in range(TURNS):
            spin = _rotvec_matrix(np.array([0.0, 0.0, turn * math.pi / 2]))
            T_link_tag = np.eye(4)
            T_link_tag[:3, :3] = base @ spin
            T_link_tag[:3, 3] = START_OFFSET_M
            T_cam_base = T_cam_tag @ invert(T_link_tag) @ invert(poses[0])
            starts.append(np.r_[_params(T_cam_base), _params(T_link_tag)])
    return starts


def fit(
    frames: TagFrames,
    kinematics,  # noqa: ANN001 - Kinematics to the tag link
    camera: NDArray[np.float64],
    size_m: float,
    start: NDArray[np.float64] | None = None,
    poses: NDArray[np.float64] | None = None,
) -> TagFit:
    """Fit ``T_cam_base`` and ``T_link_tag`` to the frames' corners."""
    if len(frames) < 2:
        raise ValueError("hand-eye needs still frames with the tag")
    poses = link_poses(kinematics, frames.q) if poses is None else poses
    if start is None:
        best = None
        for x0 in _starts(frames, poses, camera, size_m):
            result = _solve(
                x0, poses, frames.corners, camera, size_m, START_EVALS
            )
            if best is None or result.cost < best.cost:
                best = result
        start = best.x
    result = _solve(start, poses, frames.corners, camera, size_m, FINAL_EVALS)
    solved = TagFit(
        T_cam_base=_transform(result.x[:6]),
        T_link_tag=_transform(result.x[6:]),
        median_px=0.0,
        p90_px=0.0,
        frames=len(frames),
    )
    errors = corner_errors(solved, poses, frames.corners, camera, size_m)
    solved.median_px = float(np.median(errors))
    solved.p90_px = float(np.percentile(errors, 90))
    return solved


def check_episodes(
    frames: TagFrames,
    kinematics,  # noqa: ANN001
    camera: NDArray[np.float64],
    size_m: float,
    full: TagFit,
    max_episodes: int | None = None,
) -> list[EpisodeCheck]:
    """Refit with each episode left out; score it on that episode. With
    ``max_episodes``, only the last that many episodes are left out."""
    poses = link_poses(kinematics, frames.q)
    start = np.r_[_params(full.T_cam_base), _params(full.T_link_tag)]
    base = invert(full.T_cam_base)[:3, 3]
    checks = []
    episodes = np.unique(frames.episode)
    if max_episodes is not None:
        episodes = episodes[-max_episodes:]
    for episode in episodes:
        test = np.where(frames.episode == episode)[0]
        train = np.where(frames.episode != episode)[0][::CHECK_SUBSAMPLE]
        if len(train) < 2:
            continue
        part = fit(
            frames.subset(train),
            kinematics,
            camera,
            size_m,
            start=start,
            poses=poses[train],
        )
        held = corner_errors(
            part, poses[test], frames.corners[test], camera, size_m
        )
        checks.append(
            EpisodeCheck(
                episode=int(episode),
                frames=len(test),
                train_median_px=part.median_px,
                held_out_median_px=float(np.median(held)),
                held_out_p90_px=float(np.percentile(held, 90)),
                base_shift_m=float(
                    np.linalg.norm(invert(part.T_cam_base)[:3, 3] - base)
                ),
            )
        )
    return checks


def extract(dataset: Path, out: Path, first_episode: int = 0) -> int:
    """Detect every tag in the overhead video of a LeRobot-format dataset
    and write one row per detection with the frame's joints. Returns the
    number of rows."""
    import cv2
    import pandas as pd

    video_key = f"videos/observation.images.{OVERHEAD_VIDEO}"
    episodes = pd.concat(
        pd.read_parquet(p)
        for p in sorted((dataset / "meta" / "episodes").glob("*/*.parquet"))
    )
    episodes = episodes[episodes.episode_index >= first_episode]
    data = pd.concat(
        pd.read_parquet(p)
        for p in sorted((dataset / "data").glob("*/*.parquet"))
    )
    data = data[data.episode_index >= first_episode]
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    )
    rows = []
    for file_index in sorted(episodes[f"{video_key}/file_index"].unique()):
        video = (
            dataset
            / "videos"
            / f"observation.images.{OVERHEAD_VIDEO}"
            / "chunk-000"
            / f"file-{file_index:03d}.mp4"
        )
        capture = cv2.VideoCapture(str(video))
        fps = capture.get(cv2.CAP_PROP_FPS)
        wanted = {}
        in_file = episodes[episodes[f"{video_key}/file_index"] == file_index]
        for _, episode in in_file.iterrows():
            first = round(episode[f"{video_key}/from_timestamp"] * fps)
            frames = data[data.episode_index == episode.episode_index]
            for _, row in frames.iterrows():
                wanted[first + int(row.frame_index)] = (
                    int(episode.episode_index),
                    int(row.frame_index),
                    np.asarray(row["observation.state"], dtype=float),
                )
        index = 0
        while True:
            ok, image = capture.read()
            if not ok:
                break
            if index in wanted:
                episode, frame, state = wanted[index]
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                found, ids, _ = detector.detectMarkers(gray)
                for tag, quad in zip(
                    [] if ids is None else ids.ravel(), found, strict=False
                ):
                    rows.append(
                        [episode, frame, int(tag), *quad[0].ravel(), *state]
                    )
            index += 1
        capture.release()
    header = ["episode", "frame", "tag"]
    header += [f"c{k}{a}" for k in range(CORNERS) for a in "uv"]
    header += list(STATE_COLUMNS)
    with out.open("w", newline="\n") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    return len(rows)


def world_base(T_world_cam: Transform, T_cam_base: Transform) -> Transform:
    """The robot base in world: camera in world, then base in camera."""
    return T_world_cam @ T_cam_base


def world_from_overhead(
    color_path: Path, depth_path: Path, config: CellConfig
) -> Transform | None:
    """The overhead camera pose in world from the taped square, using one
    colour image and the median of a recorded depth clip."""
    import cv2

    from shalemaro.perception.intrinsics import load_intrinsics
    from shalemaro.perception.survey import analyse_frame

    color = cv2.imread(str(color_path))
    depth = np.median(np.load(depth_path)["depth"], axis=0).astype(np.uint16)
    result = analyse_frame(
        color, depth, load_intrinsics(config, "overhead"), config
    )
    return result.T_world_cam


@dataclass
class RowsFit:
    """A fit from an ``extract`` file, with its checks."""

    fit: TagFit
    checks: list[EpisodeCheck]
    link: str
    tag: int
    episodes: int


def fit_rows(
    rows: Path,
    config: CellConfig,
    check: bool = True,
    max_episodes: int | None = None,
) -> RowsFit:
    """Load the still frames of the gripper tag from ``rows``, fit, and
    (with ``check``) leave episodes out. Raises ``ValueError`` with a
    message for the operator when it cannot."""
    from shalemaro.perception.intrinsics import load_intrinsics
    from shalemaro.perception.survey import gripper_tag_id
    from shalemaro.policy.joints import ArmJoints
    from shalemaro.policy.kinematics import BASE_LINK, Kinematics

    tag = gripper_tag_id(config)
    if tag is None:
        raise ValueError("station.toml: set [calibration] gripper_tag")
    link = config.raw.get("calibration", {}).get("gripper_tag_link", JAW_LINK)
    arm = ArmJoints.from_config(config.raw["arm"])

    def to_radians(robot: dict[str, float]) -> NDArray[np.float64]:
        gripper = arm.maps["gripper"].to_rad(robot["gripper.pos"])
        return np.r_[arm.to_radians(robot), gripper]

    plates = [s.tag for s in config.stations if s.tag is not None]
    frames = load_rows(
        rows, to_radians, tag, reference_tag=plates[0] if plates else None
    )
    camera = load_intrinsics(config, "overhead").matrix()
    kinematics = Kinematics(base=BASE_LINK, tip=link)
    size = config.tag_size_m
    full = fit(frames, kinematics, camera, size)
    checks = (
        check_episodes(frames, kinematics, camera, size, full, max_episodes)
        if check
        else []
    )
    return RowsFit(full, checks, link, tag, len(np.unique(frames.episode)))


def calibration_from_fit(fitted: RowsFit, T_world_cam: Transform):  # noqa: ANN201
    """A ``handeye.Calibration`` from a fit and the overhead camera pose
    in world."""
    from shalemaro.perception import handeye

    full = fitted.fit
    return handeye.Calibration(
        T_world_base=world_base(T_world_cam, full.T_cam_base),
        pairs=full.frames,
        T_world_cam={"overhead": T_world_cam},
        world_source="gripper_tag",
        tag_link=fitted.link,
        T_link_tag=full.T_link_tag,
        fit_median_px=full.median_px,
        created_unix=time.time(),
    )


def _main() -> None:
    from shalemaro import config as cell_config
    from shalemaro.perception import handeye

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    ex = sub.add_parser("extract", help="tag corners and joints per frame")
    ex.add_argument("dataset", type=Path)
    ex.add_argument("out", type=Path)
    ex.add_argument("--first-episode", type=int, default=0)
    fi = sub.add_parser("fit", help="solve, check and save")
    fi.add_argument("rows", type=Path)
    fi.add_argument("--check", action="store_true")
    fi.add_argument("--color", type=Path, help="overhead colour image")
    fi.add_argument("--depth", type=Path, help="overhead depth clip (npz)")
    fi.add_argument("--save", action="store_true")
    args = parser.parse_args()

    if args.command == "extract":
        count = extract(args.dataset, args.out, args.first_episode)
        print(f"{count} detections -> {args.out}")
        return

    config = cell_config.load()
    try:
        fitted = fit_rows(args.rows, config, check=args.check)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    full = fitted.fit
    print(
        f"{full.frames} still frames of tag {fitted.tag} in "
        f"{fitted.episodes} episodes"
    )
    base = invert(full.T_cam_base)[:3, 3]
    print(
        f"fit: median {full.median_px:.2f} px, p90 {full.p90_px:.2f} px, "
        f"base in camera {np.round(base, 3)} m"
    )
    print(
        f"tag centre in {fitted.link}: "
        f"{np.round(full.T_link_tag[:3, 3] * 1000, 1)} mm"
    )
    for c in fitted.checks:
        print(
            f"episode {c.episode} left out ({c.frames} frames): "
            f"held-out median {c.held_out_median_px:.2f} px, "
            f"p90 {c.held_out_p90_px:.2f} px, "
            f"base moves {c.base_shift_m * 1000:.1f} mm"
        )
    if not args.save:
        return
    if args.color is None or args.depth is None:
        raise SystemExit("--save needs --color and --depth for world")
    T_world_cam = world_from_overhead(args.color, args.depth, config)
    if T_world_cam is None:
        raise SystemExit("the taped square was not found: no world frame")
    print(f"saved {handeye.save(calibration_from_fit(fitted, T_world_cam))}")


if __name__ == "__main__":
    _main()
