"""Auto hand-eye: where the robot base sits in the world.

At about 10 arm poses, the gripper tag's centre is known twice: in
``base`` from forward kinematics, and in ``world`` from the overhead
camera. Kabsch over those pairs gives ``T_world_base``; no touch points.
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
    """What defined world when this was solved: workspace_tags or
    pick_area."""
    created_unix: float = 0.0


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
    )
