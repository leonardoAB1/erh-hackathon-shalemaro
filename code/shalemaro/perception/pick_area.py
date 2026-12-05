"""The fixed pick area: a black taped square frame on the white table.

Found in the overhead colour image as a dark quadrilateral outline that
encloses a light interior. The pick area is the interior (inside the
tape), where the loose bricks lie. Its plane comes from depth when there
is depth, otherwise from the world plane ``[pick_area] plane_z_m``.

Corners run clockwise on screen, starting at the interior corner nearest
the robot base in the image (``base_px``). That first corner is the origin
of ``world`` (see ``survey.world_from_pick_area``).

Config (all optional), in ``station.toml``::

    [pick_area]
    base_px = [u, v]             # robot base in the overhead image
    corners_px = [[u, v], ...]   # interior corners, when not detected
    outer_corners_px = [[u, v], ...]  # outside tape corners, likewise
    plane_z_m = 0.0              # table height in world, without depth
    demo_polygon_world = [[x, y], ...]  # where the pick demos reached
"""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from shalemaro.contracts import Pose
from shalemaro.perception.frames import Transform, apply, invert
from shalemaro.perception.intrinsics import MM_PER_M, Intrinsics

DARK_VALUE = 70
"""HSV value (0-255) below which a pixel counts as black tape."""
CLOSE_KERNEL_PX = 5
MIN_INNER_AREA_FRACTION = 0.01
"""Smallest interior, as a share of the image area."""
MAX_OUTER_AREA_FRACTION = 0.5
MIN_SQUARENESS = 0.9
"""Hull area over the area of its fitted quadrilateral."""
MIN_FILL = 0.3
MAX_FILL = 0.92
"""Interior area over outer area: a frame, not a solid blob or a line."""
TAPE_SAMPLES = 10
"""Probes per edge when checking that tape surrounds the interior."""
TAPE_PROBE_PX = 6
MIN_TAPE_FRACTION = 0.5
EDGE_BAND_PX = 12
"""Boundary points this close to an edge are fitted to it."""
MIN_EDGE_POINTS = 10
REFINE_ITERATIONS = 2
"""Outer quad area over interior quad area; above it the tape's outline
has merged with other dark things (cables, the arm) and is not kept."""
APPROX_STEPS = 20
APPROX_MAX_FRACTION = 0.1
QUAD = 4
PLANE_ITERATIONS = 3
PLANE_TRIM = 2.5
"""Drop points further than this many median residuals from the plane."""
MIN_PLANE_POINTS = 50
PLANE_STRIDE = 4
"""Sample every n-th pixel when fitting the depth plane."""


@dataclass(frozen=True)
class PickArea:
    corners_px: NDArray[np.float64]
    """(4, 2) interior corners, clockwise on screen, first the one nearest
    the robot base (from the top left when ``base_px`` is not set)."""
    outer_px: NDArray[np.float64] | None = None
    """(4, 2) outer corners of the tape, when detected in the image."""
    corners_world: NDArray[np.float64] | None = None
    """(4, 3) interior corners in ``frame``."""
    frame: str = "world"
    source: str = "image"
    """image (detected now) or config (``corners_px`` fallback)."""

    @property
    def center_px(self) -> tuple[float, float]:
        u, v = self.corners_px.mean(axis=0)
        return float(u), float(v)

    @property
    def pose(self) -> Pose | None:
        """Centre, yaw of the first edge and plane z, in ``frame``."""
        if self.corners_world is None:
            return None
        x, y, z = self.corners_world.mean(axis=0)
        edge = self.corners_world[1] - self.corners_world[0]
        yaw = math.atan2(edge[1], edge[0])
        return Pose(self.frame, float(x), float(y), float(z), yaw)

    @property
    def plane_z(self) -> float | None:
        if self.corners_world is None:
            return None
        return float(self.corners_world[:, 2].mean())

    def contains_px(self, u: float, v: float) -> bool:
        return point_in_polygon(self.corners_px, (u, v))

    def contains_world(self, x: float, y: float) -> bool:
        if self.corners_world is None:
            raise ValueError("pick area has no world corners")
        return point_in_polygon(self.corners_world[:, :2], (x, y))


def point_in_polygon(polygon: ArrayLike, point: ArrayLike) -> bool:
    """Even-odd test; works for any simple polygon, convex or not."""
    vertices = np.asarray(polygon, dtype=float)
    x, y = np.asarray(point, dtype=float)
    inside = False
    for (x1, y1), (x2, y2) in zip(
        vertices, np.roll(vertices, -1, axis=0), strict=True
    ):
        if (y1 > y) != (y2 > y):
            crossing = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < crossing:
                inside = not inside
    return inside


def order_corners(corners: ArrayLike) -> NDArray[np.float64]:
    """Clockwise on screen (image y points down), from the top left."""
    points = np.asarray(corners, dtype=float).reshape(QUAD, 2)
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    points = points[np.argsort(angles)]
    start = int(np.argmin(points.sum(axis=1)))
    return np.roll(points, -start, axis=0)


def start_at(corners: NDArray[np.float64], point: ArrayLike) -> NDArray:
    """Same cyclic order, starting at the corner nearest ``point``."""
    distances = np.linalg.norm(corners - np.asarray(point, float), axis=1)
    return np.roll(corners, -int(np.argmin(distances)), axis=0)


def _quad(contour: NDArray) -> NDArray[np.float64] | None:
    import cv2

    hull = cv2.convexHull(contour)
    perimeter = cv2.arcLength(hull, True)
    for step in range(1, APPROX_STEPS + 1):
        epsilon = perimeter * APPROX_MAX_FRACTION * step / APPROX_STEPS
        approx = cv2.approxPolyDP(hull, epsilon, True)
        if len(approx) == QUAD:
            return order_corners(approx.reshape(QUAD, 2))
        if len(approx) < QUAD:
            return None
    return None


def _tape_fraction(dark: NDArray[np.uint8], quad: NDArray[np.float64]) -> float:
    """Share of points just outside the quad's edges that are dark, for
    the worst edge."""
    center = quad.mean(axis=0)
    steps = np.linspace(0.1, 0.9, TAPE_SAMPLES)[:, None]
    shares = []
    for start, end in zip(quad, np.roll(quad, -1, axis=0), strict=True):
        points = start + steps * (end - start)
        outward = points - center
        outward /= np.maximum(np.linalg.norm(outward, axis=1, keepdims=True), 1)
        shares.append(
            float(_is_dark(dark, points + TAPE_PROBE_PX * outward).mean())
        )
    return min(shares)


def _interior(
    dark: NDArray[np.uint8], outer: NDArray[np.float64]
) -> NDArray[np.float64] | None:
    """Quad of the largest light region inside the outer quad, with its
    edges refitted to where that region meets the tape."""
    import cv2

    inside = np.zeros_like(dark)
    cv2.fillConvexPoly(inside, np.round(outer).astype(np.int32), 1)
    light = (inside > 0) & (dark == 0)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        light.astype(np.uint8)
    )
    if count < 2:
        return None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    region = (labels == largest).astype(np.uint8)
    contours, _ = cv2.findContours(
        region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    contour = max(contours, key=cv2.contourArea)
    quad = _quad(contour)
    if quad is None:
        return None
    return _refine_edges(dark, contour.reshape(-1, 2).astype(float), quad)


def _is_dark(
    dark: NDArray[np.uint8], points: NDArray[np.float64]
) -> NDArray[np.bool_]:
    """Per (u, v) point: inside the image and dark."""
    rows, cols = dark.shape
    u, v = np.round(points).astype(int).T
    inside = (u >= 0) & (u < cols) & (v >= 0) & (v < rows)
    hits = np.zeros(len(points), dtype=bool)
    hits[inside] = dark[v[inside], u[inside]] > 0
    return hits


def _refine_edges(
    dark: NDArray[np.uint8],
    boundary: NDArray[np.float64],
    quad: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Fit each edge to the boundary points that border tape.

    Where the arm or a brick covers the tape near a corner, the region
    leaks and its hull corner moves; boundary points there have no tape
    just outside, so they are left out of the line fits, and the corner
    comes back as the crossing of the two fitted edges.
    """
    import cv2

    center = boundary.mean(axis=0)
    outward = boundary - center
    outward /= np.maximum(np.linalg.norm(outward, axis=1, keepdims=True), 1)
    points = boundary[_is_dark(dark, boundary + TAPE_PROBE_PX * outward)]
    for _ in range(REFINE_ITERATIONS):
        lines = []
        for start, end in zip(quad, np.roll(quad, -1, axis=0), strict=True):
            edge = end - start
            length = float(np.linalg.norm(edge))
            direction = edge / max(length, 1e-9)
            relative = points - start
            along = relative @ direction
            across = np.abs(
                relative[:, 0] * direction[1] - relative[:, 1] * direction[0]
            )
            near = (across < EDGE_BAND_PX) & (along > 0) & (along < length)
            if near.sum() < MIN_EDGE_POINTS:
                return quad
            vx, vy, x0, y0 = cv2.fitLine(
                points[near].astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01
            ).ravel()
            lines.append((np.array([x0, y0]), np.array([vx, vy])))
        corners = []
        for index in range(QUAD):
            (p1, d1), (p2, d2) = lines[index - 1], lines[index]
            matrix = np.column_stack((d1, -d2))
            if abs(np.linalg.det(matrix)) < 1e-6:
                return quad
            t, _ = np.linalg.solve(matrix, p2 - p1)
            corners.append(p1 + t * d1)
        quad = np.array(corners)
    return quad


def find_frame(
    image: NDArray[np.uint8],
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """Interior and outer corners of the largest dark square frame.

    Each dark blob whose convex hull is a quadrilateral is a candidate
    outer edge. Its interior is the largest light region inside that
    quad, taken as a convex hull, so bricks, their shadows and a small gap
    in the tape do not change the corners.
    """
    import cv2

    value = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 2]
    dark = (value < DARK_VALUE).astype(np.uint8)
    kernel = np.ones((CLOSE_KERNEL_PX, CLOSE_KERNEL_PX), np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(
        dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    image_area = image.shape[0] * image.shape[1]
    min_area = MIN_INNER_AREA_FRACTION * image_area
    max_area = MAX_OUTER_AREA_FRACTION * image_area
    best = None
    best_area = 0.0
    for contour in contours:
        hull_area = cv2.contourArea(cv2.convexHull(contour))
        if not max(min_area, best_area) < hull_area < max_area:
            continue
        outer = _quad(contour)
        if outer is None:
            continue
        outer_area = cv2.contourArea(outer.astype(np.float32))
        if hull_area < MIN_SQUARENESS * outer_area:
            continue
        inner = _interior(dark, outer)
        if inner is None:
            continue
        inner_area = cv2.contourArea(inner.astype(np.float32))
        if not MIN_FILL <= inner_area / outer_area <= MAX_FILL:
            continue
        if _tape_fraction(dark, inner) < MIN_TAPE_FRACTION:
            continue
        best, best_area = (inner, outer), hull_area
    return best


def fit_plane(
    points: NDArray[np.float64],
) -> tuple[NDArray[np.float64], float] | None:
    """Robust plane ``n . p = d`` with unit ``n`` (trimmed least squares)."""
    current = points
    for _ in range(PLANE_ITERATIONS):
        if len(current) < MIN_PLANE_POINTS:
            return None
        center = current.mean(axis=0)
        _, _, vt = np.linalg.svd(current - center, full_matrices=False)
        normal = vt[-1]
        distance = float(normal @ center)
        error = np.abs(points @ normal - distance)
        limit = PLANE_TRIM * max(float(np.median(error)), 1e-4)
        current = points[error <= limit]
    if normal[2] > 0:
        normal, distance = -normal, -distance
    return normal, distance


def depth_points(
    depth_mm: NDArray[np.uint16],
    intrinsics: Intrinsics,
    mask: NDArray[np.bool_],
    stride: int = PLANE_STRIDE,
) -> NDArray[np.float64]:
    """Camera-frame points (metres) of valid depth under ``mask``."""
    rows, cols = np.nonzero(mask[::stride, ::stride])
    rows, cols = rows * stride, cols * stride
    z = depth_mm[rows, cols].astype(float) / MM_PER_M
    keep = z > 0
    rows, cols, z = rows[keep], cols[keep], z[keep]
    x = (cols - intrinsics.cx) * z / intrinsics.fx
    y = (rows - intrinsics.cy) * z / intrinsics.fy
    return np.column_stack((x, y, z))


def intersect(
    ray: NDArray[np.float64], normal: NDArray[np.float64], distance: float
) -> NDArray[np.float64] | None:
    """Where a ray from the camera origin meets ``n . p = d``."""
    denominator = float(normal @ ray)
    if abs(denominator) < 1e-9:
        return None
    scale = distance / denominator
    return ray * scale if scale > 0 else None


def polygon_mask(
    shape: tuple[int, int], polygon: NDArray[np.float64]
) -> NDArray[np.bool_]:
    import cv2

    mask = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(mask, np.round(polygon).astype(np.int32), 1)
    return mask.astype(bool)


def camera_plane(
    depth_mm: NDArray[np.uint16] | None,
    intrinsics: Intrinsics,
    region_px: NDArray[np.float64],
    T_world_cam: Transform | None,
    plane_z_world: float,
) -> tuple[NDArray[np.float64], float] | None:
    """The table plane under ``region_px`` in the camera frame."""
    if depth_mm is not None:
        mask = polygon_mask(depth_mm.shape, region_px)
        plane = fit_plane(depth_points(depth_mm, intrinsics, mask))
        if plane is not None:
            return plane
    if T_world_cam is None:
        return None
    T_cam_world = invert(T_world_cam)
    normal = T_cam_world[:3, :3] @ np.array([0.0, 0.0, 1.0])
    origin = apply(T_cam_world, np.array([0.0, 0.0, plane_z_world]))
    return normal, float(normal @ origin)


def pixels_to_plane(
    pixels: NDArray[np.float64],
    intrinsics: Intrinsics,
    plane: tuple[NDArray[np.float64], float],
) -> NDArray[np.float64] | None:
    """Camera-frame points where the pixels' rays meet the plane."""
    points = []
    for u, v in pixels:
        point = intersect(intrinsics.ray(u, v), *plane)
        if point is None:
            return None
        points.append(point)
    return np.array(points)


def locate_pick_area(
    image: NDArray[np.uint8],
    intrinsics: Intrinsics,
    *,
    depth_mm: NDArray[np.uint16] | None = None,
    T_world_cam: Transform | None = None,
    world_frame: str = "world",
    config: dict | None = None,
) -> PickArea | None:
    """Find the square in the image and place it in the world.

    ``config`` is the ``[pick_area]`` table. Without ``T_world_cam`` the
    corners are given in the camera frame (``world_frame`` names it).
    """
    settings = config or {}
    found = find_frame(image)
    source = "image"
    outer = None
    if found is not None:
        inner, outer = found
    elif "corners_px" in settings:
        inner = order_corners(settings["corners_px"])
        source = "config"
    else:
        return None
    if outer is None and "outer_corners_px" in settings:
        outer = order_corners(settings["outer_corners_px"])
    base = settings.get("base_px")
    if base is not None:
        inner = start_at(inner, base)
        if outer is not None:
            outer = start_at(outer, base)
    region = outer if outer is not None else inner
    plane = camera_plane(
        depth_mm,
        intrinsics,
        region,
        T_world_cam,
        float(settings.get("plane_z_m", 0.0)),
    )
    corners_world = None
    if plane is not None:
        corners_cam = pixels_to_plane(inner, intrinsics, plane)
        if corners_cam is not None:
            corners_world = (
                corners_cam
                if T_world_cam is None
                else apply(T_world_cam, corners_cam)
            )
    return PickArea(
        corners_px=inner,
        outer_px=outer,
        corners_world=corners_world,
        frame=world_frame,
        source=source,
    )
