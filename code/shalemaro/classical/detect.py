"""Find Lego bricks with the overhead RealSense: depth above table + colour.

The table is fitted as a plane in image space without camera intrinsics:
for a pinhole camera, 1/Z of a plane is linear in the pixel coordinates,
so ``1/Z = a*u + b*v + c``. Pixels that rise 8 to 80 mm above that plane,
are saturated in colour and lie inside the black workspace square are
bricks.
"""

from dataclasses import dataclass

import numpy as np

PLANE_SAMPLES = 4000
PLANE_ITERS = 300
PLANE_TOL_MM = 6.0
MIN_HEIGHT_MM = 8.0
MAX_HEIGHT_MM = 80.0
MIN_SATURATION = 90
MIN_AREA_PX = 150
MAX_AREA_PX = 6000
OPEN_KERNEL_PX = 5
DARK_VALUE = 70
MIN_SQUARE_AREA_PX = 20000
SQUARE_INSET_PX = 6
SQUARE_APPROX_FRAC = 0.03
SQUARE_ASPECT = 1.3

# OpenCV hue runs 0 to 180. Upper bounds, checked in order.
HUE_NAMES: tuple[tuple[float, str], ...] = (
    (8, "red"),
    (20, "orange"),
    (32, "yellow"),
    (55, "lime"),
    (85, "green"),
    (125, "blue"),
    (150, "purple"),
    (175, "pink"),
    (181, "red"),
)


@dataclass(frozen=True)
class Brick:
    """One detected brick in overhead image pixels."""

    color: str
    center: tuple[float, float]
    yaw_deg: float
    size_px: tuple[float, float]
    height_mm: float
    area_px: int

    @property
    def is_square(self) -> bool:
        """Whether the footprint is square (2x2), so yaw repeats every 90."""
        long, short = max(self.size_px), min(self.size_px)
        return long < SQUARE_ASPECT * short


def color_name(hue: float) -> str:
    """Name an OpenCV hue (0 to 180)."""
    for upper, name in HUE_NAMES:
        if hue < upper:
            return name
    return "red"


def fit_table_plane(depth_mm: np.ndarray, seed: int = 0) -> np.ndarray | None:
    """RANSAC fit of ``1/Z = a*u + b*v + c`` to the valid depth pixels.

    Returns:
        ``(a, b, c)``, or ``None`` if there is too little valid depth.
    """
    h, w = depth_mm.shape
    flat = depth_mm.reshape(-1).astype(np.float64)
    valid = np.flatnonzero(flat > 0)
    if len(valid) < PLANE_SAMPLES:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.choice(valid, PLANE_SAMPLES, replace=False)
    u, v = idx % w, idx // w
    a = np.c_[u, v, np.ones(len(idx))]
    z = flat[idx]
    best: np.ndarray | None = None
    for _ in range(PLANE_ITERS):
        pick = rng.choice(len(idx), 3, replace=False)
        try:
            p = np.linalg.solve(a[pick], 1.0 / z[pick])
        except np.linalg.LinAlgError:
            continue
        pred = a @ p
        with np.errstate(divide="ignore"):
            inliers = np.abs(1.0 / pred - z) < PLANE_TOL_MM
        if best is None or inliers.sum() > best.sum():
            best = inliers
    if best is None or best.sum() < 3:
        return None
    return np.linalg.lstsq(a[best], 1.0 / z[best], rcond=None)[0]


def height_above_plane(depth_mm: np.ndarray, plane: np.ndarray) -> np.ndarray:
    """Millimetres each pixel sits in front of the table, 0 where invalid.

    Measured along the camera ray, which is close enough to vertical height
    for thresholding.
    """
    h, w = depth_mm.shape
    v, u = np.mgrid[0:h, 0:w]
    with np.errstate(divide="ignore"):
        table = 1.0 / (plane[0] * u + plane[1] * v + plane[2])
    z = depth_mm.astype(np.float64)
    return np.where(z > 0, table - z, 0.0)


def workspace_mask(rgb: np.ndarray) -> np.ndarray | None:
    """Inside of the black tape square, or ``None`` if it is not seen."""
    import cv2

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    dark = (hsv[..., 2] < DARK_VALUE).astype(np.uint8)
    contours, hierarchy = cv2.findContours(
        dark, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    if hierarchy is None:
        return None
    best, best_area = None, 0.0
    for i, contour in enumerate(contours):
        if hierarchy[0][i][3] < 0:
            continue  # want holes: the bright inside of a dark frame
        area = cv2.contourArea(contour)
        if area < MIN_SQUARE_AREA_PX or area <= best_area:
            continue
        peri = cv2.arcLength(contour, True)
        poly = cv2.approxPolyDP(contour, SQUARE_APPROX_FRAC * peri, True)
        if len(poly) == 4:
            best, best_area = poly, area
    if best is None:
        return None
    mask = np.zeros(rgb.shape[:2], np.uint8)
    cv2.fillPoly(mask, [best], 1)
    kernel = np.ones((SQUARE_INSET_PX, SQUARE_INSET_PX), np.uint8)
    return cv2.erode(mask, kernel).astype(bool)


def detect_bricks(
    rgb: np.ndarray,
    depth_mm: np.ndarray,
    workspace: np.ndarray | None = None,
) -> list[Brick]:
    """Bricks in an aligned RGB + depth frame, largest first.

    Args:
        rgb: ``(H, W, 3)`` uint8 colour image.
        depth_mm: ``(H, W)`` depth in millimetres aligned to ``rgb``.
        workspace: Optional boolean mask; bricks outside it are dropped.
    """
    import cv2

    plane = fit_table_plane(depth_mm)
    if plane is None:
        return []
    height = height_above_plane(depth_mm, plane)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = (
        (height > MIN_HEIGHT_MM)
        & (height < MAX_HEIGHT_MM)
        & (hsv[..., 1] > MIN_SATURATION)
    )
    if workspace is not None:
        mask &= workspace
    kernel = np.ones((OPEN_KERNEL_PX, OPEN_KERNEL_PX), np.uint8)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    bricks = []
    for i in range(1, count):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if not MIN_AREA_PX <= area <= MAX_AREA_PX:
            continue
        sel = labels == i
        contours, _ = cv2.findContours(
            sel.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        (cx, cy), (rw, rh), angle = cv2.minAreaRect(contours[0])
        bricks.append(
            Brick(
                color=color_name(float(np.median(hsv[..., 0][sel]))),
                center=(float(cx), float(cy)),
                yaw_deg=long_axis_deg(rw, rh, angle),
                size_px=(float(max(rw, rh)), float(min(rw, rh))),
                height_mm=float(np.median(height[sel])),
                area_px=area,
            )
        )
    return sorted(bricks, key=lambda b: -b.area_px)


def long_axis_deg(width: float, height: float, angle: float) -> float:
    """Angle of a ``cv2.minAreaRect`` long side, folded into [-90, 90)."""
    deg = angle if width >= height else angle + 90.0
    return (deg + 90.0) % 180.0 - 90.0


def draw(rgb: np.ndarray, bricks: list[Brick]) -> np.ndarray:
    """BGR image with each brick's box, index and colour, for debugging."""
    import cv2

    out = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for i, b in enumerate(bricks):
        size = b.size_px if b.size_px else (0, 0)
        box = cv2.boxPoints((b.center, size, b.yaw_deg)).astype(np.int32)
        cv2.drawContours(out, [box], 0, (0, 0, 255), 2)
        label = f"{i}:{b.color} {b.yaw_deg:.0f}"
        org = (int(b.center[0]) + 8, int(b.center[1]) - 8)
        cv2.putText(
            out, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2
        )
    return out
