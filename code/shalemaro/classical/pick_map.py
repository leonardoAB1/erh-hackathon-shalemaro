"""Taught pick map: overhead pixel and brick angle to joint targets.

Stands in for camera calibration plus IK. You hand-guide the arm to grasp
a brick at a few spots on the table; each sample stores the brick's pixel
and angle and the joints at grasp and hover. A thin-plate spline through
the samples gives joint targets for any pixel inside the taught area. The
wrist roll is shifted by how much the new brick is turned against the
taught one.

Joint order and units follow the SO-101 driver in ``degrees`` mode:
shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll (degrees),
gripper (percent).
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

N_JOINTS = 6
ROLL = 4
MIN_SAMPLES = 3
SPLINE_SMOOTHING = 1e-3
LONG_PERIOD_DEG = 180.0
SQUARE_PERIOD_DEG = 90.0


@dataclass
class Sample:
    """One taught grasp."""

    pixel: tuple[float, float]
    yaw_deg: float
    grasp: list[float]
    hover: list[float]


@dataclass
class PickMap:
    """Taught samples, named poses and the roll sign."""

    samples: list[Sample] = field(default_factory=list)
    poses: dict[str, list[float]] = field(default_factory=dict)
    roll_sign: float = 1.0

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="\n") as f:
            json.dump(asdict(self), f, indent=1)

    @classmethod
    def load(cls, path: Path) -> "PickMap":
        data = json.loads(path.read_text())
        samples = [Sample(**s) for s in data.pop("samples", [])]
        return cls(samples=samples, **data)

    def inside(self, pixel: tuple[float, float]) -> bool:
        """Whether a pixel lies inside the convex hull of the samples."""
        pts = np.array([s.pixel for s in self.samples])
        if len(pts) < MIN_SAMPLES:
            return False
        return point_in_polygon(np.asarray(pixel, float), convex_hull(pts))

    def predict(
        self,
        pixel: tuple[float, float],
        yaw_deg: float,
        square: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Joint targets ``(hover, grasp)`` for a brick.

        Raises:
            ValueError: With fewer than ``MIN_SAMPLES`` samples.
        """
        if len(self.samples) < MIN_SAMPLES:
            msg = f"need at least {MIN_SAMPLES} taught samples"
            raise ValueError(msg)
        pts = np.array([s.pixel for s in self.samples], float)
        grasp = np.array([s.grasp for s in self.samples], float)
        hover = np.array([s.hover for s in self.samples], float)
        yaws = np.array([s.yaw_deg for s in self.samples], float)
        # Roll with the brick's own turn taken out, unwrapped so samples
        # taught 180 degrees apart do not cancel.
        base = grasp[:, ROLL] - self.roll_sign * yaws
        base = unwrap_to(base, base[0], LONG_PERIOD_DEG)
        values = np.c_[grasp, hover, base]
        out = ThinPlateSpline(pts, values).predict(np.asarray(pixel, float))
        g, h, roll_base = out[:N_JOINTS], out[N_JOINTS:-1], out[-1]
        period = SQUARE_PERIOD_DEG if square else LONG_PERIOD_DEG
        roll = roll_base + self.roll_sign * yaw_deg
        roll = float(unwrap_to(np.array([roll]), g[ROLL], period)[0])
        g[ROLL] = roll
        h[ROLL] = roll
        return h, g


class ThinPlateSpline:
    """Thin-plate spline from 2D points to vectors, numpy only."""

    def __init__(self, points: np.ndarray, values: np.ndarray) -> None:
        self.points = points
        n = len(points)
        k = _tps_kernel(_pairwise(points, points))
        k += SPLINE_SMOOTHING * np.eye(n)
        p = np.c_[np.ones(n), points]
        a = np.zeros((n + 3, n + 3))
        a[:n, :n], a[:n, n:], a[n:, :n] = k, p, p.T
        b = np.zeros((n + 3, values.shape[1]))
        b[:n] = values
        self.coef = np.linalg.lstsq(a, b, rcond=None)[0]

    def predict(self, point: np.ndarray) -> np.ndarray:
        n = len(self.points)
        k = _tps_kernel(_pairwise(point[None], self.points))[0]
        p = np.r_[1.0, point]
        return k @ self.coef[:n] + p @ self.coef[n:]


def _pairwise(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(a[:, None] - b[None], axis=-1)


def _tps_kernel(r: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        out = r**2 * np.log(r)
    return np.nan_to_num(out)


def unwrap_to(
    angles: np.ndarray, reference: float, period: float
) -> np.ndarray:
    """Shift each angle by whole periods to lie within period/2 of ref."""
    return angles - period * np.round((angles - reference) / period)


def convex_hull(points: np.ndarray) -> np.ndarray:
    """Counter-clockwise hull (monotone chain)."""
    pts = sorted(map(tuple, points))
    if len(pts) <= 2:
        return np.array(pts)

    def cross(o: tuple, a: tuple, b: tuple) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[tuple] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def point_in_polygon(point: np.ndarray, hull: np.ndarray) -> bool:
    """Whether a point is inside (or on) a counter-clockwise convex hull."""
    if len(hull) < MIN_SAMPLES:
        return False
    for i in range(len(hull)):
        a, b = hull[i], hull[(i + 1) % len(hull)]
        edge, rel = b - a, point - a
        if edge[0] * rel[1] - edge[1] * rel[0] < 0:
            return False
    return True
