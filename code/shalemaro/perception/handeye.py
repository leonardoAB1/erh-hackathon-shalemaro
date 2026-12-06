"""Hand-eye: where the robot base sits in the world.

Kabsch over pairs of the same point known in ``base`` (forward
kinematics) and in ``world`` gives ``T_world_base``. Two ways to get the
pairs; this module only solves, it never moves the arm:

- **Gripper tag** (optional, when the gripper carries a tag): at about 10
  arm poses, the tag centre from FK and as seen by the overhead camera.
- **Tape corners** (no gripper tag): a person jogs the gripper tip onto
  the 4 interior tape corners, in ``PickArea.corners_world`` order (first
  the corner nearest the robot base, the world origin, then clockwise as
  seen from the overhead camera), and reads FK at each. See
  ``calibrate_from_corners``.

The result, with the camera pose used, is saved as ``calibration.json``
in the data folder (``SHALEMARO_DATA_DIR``), never in git.
"""

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from shalemaro.bench.paths import DATA_DIR_ENV, REPO_ROOT
from shalemaro.perception.frames import (
    MIN_KABSCH_POINTS,
    Transform,
    kabsch,
    residuals,
)

CALIBRATION_FILE = "calibration.json"
CALIBRATION_VERSION = 1
MIN_HAND_EYE_PAIRS = 4
"""Kabsch needs 3; one more gives a residual that means something."""
TAPE_CORNERS = 4


@dataclass
class Calibration:
    T_world_base: Transform | None = None
    rms_m: float | None = None
    """RMS hand-eye residual over the pairs."""
    max_m: float | None = None
    pairs: int = 0
    T_world_cam: dict[str, Transform] = field(default_factory=dict)
    """Last good camera pose per camera, used when no workspace tag is
    seen at Survey."""
    world_source: str = ""
    """Where the pairs came from: gripper_tag or tape_corners."""
    created_unix: float = 0.0
    tag_link: str = ""
    """With ``gripper_tag``: the link the tag is fixed to."""
    T_link_tag: Transform | None = None
    """With ``gripper_tag``: the tag's pose in ``tag_link``, for the live
    gripper pose and the drift check."""
    fit_median_px: float | None = None
    """With ``gripper_tag``: median corner reprojection error."""


def solve_hand_eye(
    points_base: ArrayLike, points_world: ArrayLike
) -> tuple[Transform, float, float]:
    """``T_world_base`` with RMS and max residual (metres).

    ``points_base[i]`` is the gripper tag centre from FK and
    ``points_world[i]`` the same point seen by the camera.
    """
    base = np.asarray(points_base, dtype=float).reshape(-1, 3)
    world = np.asarray(points_world, dtype=float).reshape(-1, 3)
    if len(base) < max(MIN_HAND_EYE_PAIRS, MIN_KABSCH_POINTS):
        raise ValueError(f"hand-eye needs {MIN_HAND_EYE_PAIRS} pairs or more")
    transform = kabsch(base, world)
    errors = residuals(transform, base, world)
    return (
        transform,
        float(np.sqrt((errors**2).mean())),
        float(errors.max()),
    )


def calibrate(
    points_base: ArrayLike,
    points_world: ArrayLike,
    *,
    T_world_cam: dict[str, Transform] | None = None,
    world_source: str = "",
) -> Calibration:
    transform, rms, worst = solve_hand_eye(points_base, points_world)
    return Calibration(
        T_world_base=transform,
        rms_m=rms,
        max_m=worst,
        pairs=len(np.asarray(points_base).reshape(-1, 3)),
        T_world_cam=dict(T_world_cam or {}),
        world_source=world_source,
        created_unix=time.time(),
    )


def calibrate_from_corners(
    tip_points_base: ArrayLike,
    corners_world: ArrayLike,
    *,
    T_world_cam: dict[str, Transform] | None = None,
) -> Calibration:
    """Hand-eye from the gripper tip touched to the 4 tape corners.

    ``tip_points_base`` are the FK tip positions, in the order of
    ``corners_world`` (``PickArea.corners_world`` from a survey with
    depth, already in world).
    """
    tips = np.asarray(tip_points_base, dtype=float).reshape(-1, 3)
    corners = np.asarray(corners_world, dtype=float).reshape(-1, 3)
    if len(tips) != TAPE_CORNERS or len(corners) != TAPE_CORNERS:
        raise ValueError("touch each of the 4 tape corners once")
    return calibrate(
        tips, corners, T_world_cam=T_world_cam, world_source="tape_corners"
    )


def with_camera(
    calibration: Calibration | None, camera: str, T_world_cam: Transform
) -> Calibration:
    """The calibration with this camera's latest pose, for the Survey's
    fallback when the square is not seen."""
    updated = calibration or Calibration(created_unix=time.time())
    updated.T_world_cam[camera] = np.asarray(T_world_cam, dtype=float)
    return updated


def calibration_path() -> Path:
    base = Path(os.environ.get(DATA_DIR_ENV, REPO_ROOT / "data"))
    return base / CALIBRATION_FILE


def _matrix(value: list | None) -> Transform | None:
    return None if value is None else np.asarray(value, dtype=float)


def save(calibration: Calibration, path: Path | None = None) -> Path:
    path = path or calibration_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "version": CALIBRATION_VERSION,
        "T_world_base": None
        if calibration.T_world_base is None
        else calibration.T_world_base.tolist(),
        "rms_m": calibration.rms_m,
        "max_m": calibration.max_m,
        "pairs": calibration.pairs,
        "T_world_cam": {
            name: matrix.tolist()
            for name, matrix in calibration.T_world_cam.items()
        },
        "world_source": calibration.world_source,
        "created_unix": calibration.created_unix,
        "tag_link": calibration.tag_link,
        "T_link_tag": None
        if calibration.T_link_tag is None
        else calibration.T_link_tag.tolist(),
        "fit_median_px": calibration.fit_median_px,
    }
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")
    return path


def load(path: Path | None = None) -> Calibration | None:
    """The saved calibration, None when there is none yet."""
    path = path or calibration_path()
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return Calibration(
        T_world_base=_matrix(data.get("T_world_base")),
        rms_m=data.get("rms_m"),
        max_m=data.get("max_m"),
        pairs=int(data.get("pairs", 0)),
        T_world_cam={
            name: np.asarray(matrix, dtype=float)
            for name, matrix in data.get("T_world_cam", {}).items()
        },
        world_source=data.get("world_source", ""),
        created_unix=float(data.get("created_unix", 0.0)),
        tag_link=data.get("tag_link", ""),
        T_link_tag=_matrix(data.get("T_link_tag")),
        fit_median_px=data.get("fit_median_px"),
    )


Stamp = tuple[int, int]


class CalibrationFile:
    """``calibration.json`` as the HMI uses it: loaded at start, and again
    whenever someone else writes it (a copy, a fit, another tool).

    The cell's own saves update the stamp, so they are not taken as an
    outside change.
    """

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or calibration_path()
        self._seen: Stamp | None = None
        self._bad: Stamp | None = None

    def stamp(self) -> Stamp | None:
        """Modification time and size, None when there is no file."""
        try:
            info = self.path.stat()
        except FileNotFoundError:
            return None
        return info.st_mtime_ns, info.st_size

    def changed(self) -> bool:
        """The file appeared or was written since it was last read."""
        stamp = self.stamp()
        return stamp is not None and stamp not in (self._seen, self._bad)

    def load(self) -> Calibration | None:
        """The calibration on disk. Raises ``ValueError`` when the file
        does not parse (a copy still being written); it counts as changed
        again only once it is written again."""
        stamp = self.stamp()
        try:
            calibration = load(self.path)
        except (json.JSONDecodeError, KeyError, TypeError) as error:
            self._bad = stamp
            raise ValueError(f"{self.path.name} unreadable: {error}") from error
        self._seen = stamp
        return calibration

    def save(self, calibration: Calibration) -> Path:
        path = save(calibration, self.path)
        self._seen = self.stamp()
        return path
