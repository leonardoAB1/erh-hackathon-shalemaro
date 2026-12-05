"""Find foreground regions in aligned millimetre depth frames."""

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

DEFAULT_HEIGHT_MM = 8
DEFAULT_MIN_AREA = 80
KERNEL_SIZE = 3
ORIENTATION_AXIS_RATIO = 1.2
NEIGHBORS = tuple(
    (dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx
)


@dataclass(frozen=True)
class Region:
    """Image rectangle (x, y, width, height), with an exclusive far edge."""

    x: int
    y: int
    width: int
    height: int

    def slices(self, shape: tuple[int, ...]) -> tuple[slice, slice]:
        right, bottom = self.x + self.width, self.y + self.height
        if not (
            0 <= self.x < right <= shape[1] and 0 <= self.y < bottom <= shape[0]
        ):
            raise ValueError("workspace ROI is outside the image")
        return slice(self.y, bottom), slice(self.x, right)


@dataclass(frozen=True)
class Candidate:
    box: Region
    centroid_px: tuple[float, float]
    median_height_mm: float
    orientation_deg: float | None


def tape_workspace(
    shape: tuple[int, int], corners: NDArray[np.int64]
) -> tuple[Region, NDArray[np.bool_]]:
    """Rasterize four ordered corners from the taped workspace outline."""
    if corners.shape != (4, 2):
        raise ValueError("provide four (x, y) tape corners in perimeter order")
    following = np.roll(corners, -1, axis=0)
    edges = following - corners
    dx, dy = edges.T
    turns = dx * np.roll(dy, -1) - dy * np.roll(dx, -1)
    if not (np.all(turns > 0) or np.all(turns < 0)):
        raise ValueError("tape corners must form a convex quadrilateral")
    x, y = corners.min(axis=0).tolist()
    width, height = (np.ptp(corners, axis=0) + 1).tolist()
    bounds = Region(x, y, width, height)
    ys, xs = bounds.slices(shape)
    rows, cols = np.ogrid[ys, xs]
    direction = 1 if turns[0] > 0 else -1
    mask = np.ones((height, width), dtype=bool)
    for (cx, cy), (ex, ey) in zip(corners, edges, strict=True):
        mask &= direction * (ex * (rows - cy) - ey * (cols - cx)) >= 0
    workspace = np.zeros(shape, dtype=bool)
    workspace[ys, xs] = mask
    return bounds, workspace


def empty_reference(samples: NDArray[np.uint16]) -> NDArray[np.uint16]:
    """Return a per-pixel median where at least half the readings are valid."""
    if samples.ndim != 3 or len(samples) == 0 or samples.dtype != np.uint16:
        raise ValueError(
            "reference samples must be nonempty uint16 depth frames"
        )
    valid = samples != 0
    median = np.ma.median(np.ma.array(samples, mask=~valid), axis=0)
    reference = np.rint(median.filled(0)).astype(np.uint16)
    reference[valid.sum(axis=0) * 2 < len(samples)] = 0
    return reference


def _morph(mask: NDArray[np.bool_], erode: bool) -> NDArray[np.bool_]:
    # Neutral padding keeps a region that touches the rectangular ROI edge.
    padded = np.pad(mask, KERNEL_SIZE // 2, constant_values=erode)
    windows = sliding_window_view(padded, (KERNEL_SIZE, KERNEL_SIZE))
    return windows.all(axis=(-2, -1)) if erode else windows.any(axis=(-2, -1))


def _candidate(
    points: list[tuple[int, int]],
    heights: NDArray[np.int32],
    roi: Region,
    height_mm: int,
) -> Candidate | None:
    ys, xs = np.asarray(points).T
    xy = np.column_stack((xs, ys))
    center = xy.mean(axis=0)
    centered = xy - center
    eigenvalues, axes = np.linalg.eigh(centered.T @ centered)
    orientation = None
    if (
        eigenvalues[-1] > 0
        and eigenvalues[-1] >= eigenvalues[0] * ORIENTATION_AXIS_RATIO**2
    ):
        dx, dy = axes[:, -1]
        orientation = float(np.degrees(np.arctan2(dy, dx)) % 180)
    # Closing can fill pixels below the threshold; use measured heights only.
    values = heights[ys, xs]
    measured = values[values >= height_mm]
    if not len(measured):
        return None
    return Candidate(
        box=Region(
            roi.x + int(xs.min()),
            roi.y + int(ys.min()),
            int(np.ptp(xs)) + 1,
            int(np.ptp(ys)) + 1,
        ),
        centroid_px=(roi.x + float(center[0]), roi.y + float(center[1])),
        median_height_mm=float(np.median(measured)),
        orientation_deg=orientation,
    )


def extract_candidates(
    depth: NDArray[np.uint16],
    reference: NDArray[np.uint16],
    roi: Region,
    *,
    height_mm: int = DEFAULT_HEIGHT_MM,
    min_area: int = DEFAULT_MIN_AREA,
    workspace: NDArray[np.bool_] | None = None,
) -> list[Candidate]:
    """Extract foreground regions from depth aligned to the RGB image grid."""
    if (
        depth.ndim != 2
        or depth.shape != reference.shape
        or depth.dtype != np.uint16
        or reference.dtype != np.uint16
    ):
        raise ValueError(
            "depth and reference must be matching 2D uint16 arrays"
        )
    if height_mm <= 0 or min_area <= 0:
        raise ValueError("height and area thresholds must be positive")
    selection = roi.slices(depth.shape)
    current, background = depth[selection], reference[selection]
    valid = (current != 0) & (background != 0)
    if workspace is not None:
        if workspace.shape != depth.shape or workspace.dtype != np.bool_:
            raise ValueError("workspace must be a bool mask matching depth")
        valid &= workspace[selection]
    heights = background.astype(np.int32) - current
    foreground = valid & (heights >= height_mm)
    opened = _morph(_morph(foreground, erode=True), erode=False) & valid
    closed = _morph(_morph(opened, erode=False), erode=True) & valid
    remaining = set(zip(*np.nonzero(closed), strict=True))
    candidates = []
    while remaining:
        point = remaining.pop()
        queue = [point]
        points = [point]
        while queue:
            y, x = queue.pop()
            for dy, dx in NEIGHBORS:
                neighbor = (y + dy, x + dx)
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    queue.append(neighbor)
                    points.append(neighbor)
        if len(points) >= min_area:
            candidate = _candidate(points, heights, roi, height_mm)
            if candidate is not None:
                candidates.append(candidate)
    return sorted(candidates, key=lambda item: (item.box.y, item.box.x))
