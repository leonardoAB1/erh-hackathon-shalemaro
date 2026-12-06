"""Brick candidates inside the pick area, with pose and brick type.

Depth first: anything standing above the empty table is cut out by
``depth_extract.extract_candidates``. The empty table is the recorded
reference from ``depth_replay reference`` when given, otherwise a plane
fitted inside the pick area. Without depth, saturated colour inside
the pick area (the table is white, the tape black) gives the candidates.

Each candidate gets a centre, a yaw from ``cv2.minAreaRect``, a length
class from the rectangle's aspect ratio and a colour from the HSV table
below; colour and length together name one of the 8 brick types.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from shalemaro.contracts import Block, Pose
from shalemaro.perception.depth_extract import (
    Region,
    extract_candidates,
    tape_workspace,
)
from shalemaro.perception.frames import Transform, apply, invert
from shalemaro.perception.intrinsics import MM_PER_M, Intrinsics
from shalemaro.perception.pick_area import (
    PickArea,
    depth_points,
    fit_plane,
    intersect,
    point_in_polygon,
    polygon_mask,
)

BRICK_TYPES = (
    "baby_blue_long",
    "blue_short",
    "green_long",
    "green_short",
    "pink_long",
    "red_long",
    "red_short",
    "yellow_short",
)

# OpenCV HSV: hue 0-179, saturation 0-255. Measured on the overhead
# frames of pick-demos (lime and dark green, pink, both blues); red and
# yellow are nominal until they are measured.
COLOR_HUE_SAT: dict[str, tuple[float, float]] = {
    "red": (178.0, 210.0),
    "yellow": (25.0, 200.0),
    "lime": (39.0, 183.75),
    "green": (77.0, 234.0),
    "blue": (99.5, 253.5),
    "pink": (165.0, 114.0),
}
HUE_RANGE = 180.0
HUE_WEIGHT = 1.0 / 10.0
"""A hue step of 10 costs as much as a saturation step of 60."""
SAT_WEIGHT = 1.0 / 60.0
MAX_COLOR_COST = 4.0
MIN_COLOR_COST_GAP = 0.22
UNKNOWN_COLOR = "unknown"
FALLBACK_COLORS = frozenset({"lime", "green", "pink"})
"""Only measured colours that each identify a single brick type."""

BRICK_BY_COLOR_LENGTH: dict[tuple[str, str], str] = {
    ("red", "long"): "red_long",
    ("red", "short"): "red_short",
    ("yellow", "long"): "yellow_short",
    ("yellow", "short"): "yellow_short",
    ("lime", "long"): "green_long",
    ("lime", "short"): "green_long",
    ("green", "long"): "green_short",
    ("green", "short"): "green_short",
    ("blue", "long"): "baby_blue_long",
    ("blue", "short"): "blue_short",
    ("pink", "long"): "pink_long",
    ("pink", "short"): "pink_long",
}
"""Colours with a single brick type ignore the length."""

LONG_ASPECT = 1.5
"""A 2x4 brick is about 2:1 from above, a 2x2 about 1:1."""
LONG_MIN_M = 0.024
"""Between a 2x2 (15.8 mm) and a 2x4 (31.8 mm) long side."""
MIN_SATURATION = 80
MIN_VALUE = 60
MIN_COLOR_AREA_PX = 80
HEIGHT_MM = 12
"""Depth: minimum height above the empty table, as tuned for the
pick-demos replay (documentation/setup.md)."""
MIN_DEPTH_AREA_PX = 80
OPEN_KERNEL_PX = 3
MAX_TOP_M = 0.08
"""Higher above the table than a few stacked bricks: a hand or the
gripper, dropped (only checked when world is known)."""


@dataclass(frozen=True)
class BrickCandidate:
    center_px: tuple[float, float]
    rect_px: tuple[tuple[float, float], tuple[float, float], float]
    """``cv2.minAreaRect`` output: centre, (width, height), angle deg."""
    color: str
    length: str
    """long or short."""
    brick: str | None
    source: str
    """depth or color."""
    pose: Pose | None = None
    in_demo_area: bool = True

    @property
    def fallback_brick(self) -> str | None:
        """A brick ID suitable for use when held-brick identification fails."""
        return self.brick if self.color in FALLBACK_COLORS else None

    def block(self, index: int) -> Block | None:
        if self.pose is None:
            return None
        return Block(
            id=f"block_{index}",
            pose=self.pose,
            brick=self.fallback_brick,
            in_demo_area=self.in_demo_area,
            color=self.color,
        )


def _classify_hue_sat(
    hue: NDArray[np.float64], saturation: NDArray[np.float64]
) -> NDArray[np.int64]:
    costs = []
    for ref_hue, ref_sat in COLOR_HUE_SAT.values():
        diff = np.abs(hue - ref_hue) % HUE_RANGE
        diff = np.minimum(diff, HUE_RANGE - diff)
        costs.append(
            (diff * HUE_WEIGHT) ** 2
            + ((saturation - ref_sat) * SAT_WEIGHT) ** 2
        )
    ranked = np.stack(costs)
    best, next_best = np.partition(ranked, kth=1, axis=0)[:2]
    accepted = (best <= MAX_COLOR_COST) & (
        next_best - best >= MIN_COLOR_COST_GAP
    )
    return np.where(accepted, ranked.argmin(axis=0), -1)


def classify_color(hue: float, saturation: float) -> str:
    """Nearest supported colour, or unknown for weak or ambiguous samples."""
    if saturation < MIN_SATURATION:
        return UNKNOWN_COLOR
    label = _classify_hue_sat(np.array([hue]), np.array([saturation]))[0]
    return UNKNOWN_COLOR if label < 0 else tuple(COLOR_HUE_SAT)[label]


def length_class(size: tuple[float, float]) -> str:
    small, large = sorted(size)
    return "long" if large >= LONG_ASPECT * max(small, 1e-9) else "short"


def brick_type(color: str, length: str) -> str | None:
    if color == UNKNOWN_COLOR:
        return None
    return BRICK_BY_COLOR_LENGTH[(color, length)]


def _components(mask: NDArray[np.bool_], min_area: int) -> list:
    import cv2

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8)
    )
    return [
        labels == label
        for label in range(1, count)
        if stats[label, cv2.CC_STAT_AREA] >= min_area
    ]


def classify_pixels(
    hsv: NDArray[np.uint8], where: NDArray[np.bool_] | None = None
) -> NDArray[np.int64]:
    """Index into ``COLOR_HUE_SAT`` per pixel, or -1 for unqualified pixels."""
    colored = (hsv[:, :, 1] >= MIN_SATURATION) & (hsv[:, :, 2] >= MIN_VALUE)
    if where is not None:
        colored &= where
    labels = np.full(hsv.shape[:2], -1, dtype=np.int64)
    if colored.any():
        labels[colored] = _classify_hue_sat(
            hsv[:, :, 0][colored].astype(float),
            hsv[:, :, 1][colored].astype(float),
        )
    return labels


def split_by_color(
    region: NDArray[np.bool_],
    labels: NDArray[np.int64],
) -> list[tuple[NDArray[np.bool_], str]]:
    """Touching or stacked bricks of different colours, apart."""
    import cv2

    names = list(COLOR_HUE_SAT)
    kernel = np.ones((OPEN_KERNEL_PX, OPEN_KERNEL_PX), np.uint8)
    parts = []
    for index, name in enumerate(names):
        mask = region & (labels == index)
        if mask.sum() < MIN_COLOR_AREA_PX:
            continue
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
        parts += [
            (part, name)
            for part in _components(mask.astype(bool), MIN_COLOR_AREA_PX)
        ]
    if parts:
        return parts
    # Opening can remove thin colour fragments. Their votes can still
    # identify the whole region if one colour has enough support.
    accepted = labels[region & (labels >= 0)]
    votes = np.bincount(accepted, minlength=len(names))
    strongest = int(votes.argmax())
    color = (
        names[strongest]
        if votes[strongest] >= MIN_COLOR_AREA_PX
        else UNKNOWN_COLOR
    )
    return [(region, color)]


def color_regions(
    image: NDArray[np.uint8], area_mask: NDArray[np.bool_]
) -> list[NDArray[np.bool_]]:
    """Saturated, not dark, blobs inside the area."""
    import cv2

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = (
        area_mask
        & (hsv[:, :, 1] >= MIN_SATURATION)
        & (hsv[:, :, 2] >= MIN_VALUE)
    )
    kernel = np.ones((OPEN_KERNEL_PX, OPEN_KERNEL_PX), np.uint8)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    return _components(mask.astype(bool), MIN_COLOR_AREA_PX)


def plane_reference(
    depth_mm: NDArray[np.uint16],
    intrinsics: Intrinsics,
    area_mask: NDArray[np.bool_],
) -> NDArray[np.uint16] | None:
    """Depth the empty table would read, from a plane fitted in the area."""
    plane = fit_plane(depth_points(depth_mm, intrinsics, area_mask))
    if plane is None:
        return None
    normal, distance = plane
    rows, cols = np.indices(depth_mm.shape)
    rays_dot = (
        normal[0] * (cols - intrinsics.cx) / intrinsics.fx
        + normal[1] * (rows - intrinsics.cy) / intrinsics.fy
        + normal[2]
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(np.abs(rays_dot) > 1e-9, distance / rays_dot, 0.0)
    z = np.clip(z * MM_PER_M, 0, np.iinfo(np.uint16).max)
    return np.rint(z).astype(np.uint16)


@dataclass(frozen=True)
class DepthReference:
    """An empty-table depth frame and the tape corners it was built with,
    as ``depth_replay reference`` writes it (see documentation/setup.md,
    "Offline depth extraction")."""

    depth_mm: NDArray[np.uint16]
    tape_corners_px: NDArray[np.int64] | None = None


def load_reference(path: Path) -> DepthReference:
    with np.load(path) as data:
        corners = data["tape_corners"] if "tape_corners" in data else None
        return DepthReference(data["depth"], corners)


def depth_regions(
    depth_mm: NDArray[np.uint16],
    intrinsics: Intrinsics,
    area: PickArea,
    reference: DepthReference | None = None,
) -> list[NDArray[np.bool_]] | None:
    """Regions standing above the empty table, None without a reference.

    The empty table is the recorded reference when there is one (the
    colleague's tape-reference.npz), otherwise a plane fitted to the depth
    inside the tape. Either way ``depth_extract.extract_candidates`` cuts
    the regions out, inside the outside tape corners.
    """
    corners = area.outer_px if area.outer_px is not None else area.corners_px
    if reference is not None and reference.tape_corners_px is not None:
        corners = reference.tape_corners_px
    try:
        roi, workspace = tape_workspace(
            depth_mm.shape, np.round(corners).astype(np.int64)
        )
    except ValueError:
        return None
    if reference is not None and reference.depth_mm.shape == depth_mm.shape:
        empty = reference.depth_mm
    else:
        inside = polygon_mask(depth_mm.shape, area.corners_px)
        empty = plane_reference(depth_mm, intrinsics, inside)
    if empty is None:
        return None
    candidates = extract_candidates(
        depth_mm,
        empty,
        roi,
        height_mm=HEIGHT_MM,
        min_area=MIN_DEPTH_AREA_PX,
        workspace=workspace,
    )
    heights = empty.astype(np.int32) - depth_mm
    above = workspace & (depth_mm > 0) & (empty > 0) & (heights >= HEIGHT_MM)
    regions = []
    for candidate in candidates:
        box = np.zeros_like(above)
        box[_box_slices(candidate.box)] = True
        regions.append(above & box)
    return regions


def _box_slices(box: Region) -> tuple[slice, slice]:
    return (
        slice(box.y, box.y + box.height),
        slice(box.x, box.x + box.width),
    )


def _long_axis(
    rect: tuple[tuple[float, float], tuple[float, float], float],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Centre and the end of the long half-axis of a rotated rect."""
    (u, v), (width, height), angle = rect
    theta = math.radians(angle)
    axis = np.array([math.cos(theta), math.sin(theta)])
    if height > width:
        axis = np.array([-axis[1], axis[0]])
    center = np.array([u, v])
    return center, center + max(width, height) / 2 * axis


def _locate(
    rect: tuple[tuple[float, float], tuple[float, float], float],
    region: NDArray[np.bool_],
    depth_mm: NDArray[np.uint16] | None,
    intrinsics: Intrinsics,
    area: PickArea,
    T_world_cam: Transform | None,
) -> tuple[Pose, float] | None:
    """Top-surface centre and long-axis yaw in the area's frame, with the
    long side's length in metres."""
    pixels = _long_axis(rect)
    points = None
    if depth_mm is not None:
        values = depth_mm[region]
        values = values[values > 0]
        if len(values):
            z = float(np.median(values)) / MM_PER_M
            points = [intrinsics.deproject(px[0], px[1], z) for px in pixels]
            if T_world_cam is not None:
                points = [apply(T_world_cam, p) for p in points]
    if points is None and T_world_cam is not None and area.plane_z is not None:
        T_cam_world = invert(T_world_cam)
        normal = T_cam_world[:3, :3] @ np.array([0.0, 0.0, 1.0])
        origin = apply(T_cam_world, np.array([0.0, 0.0, area.plane_z]))
        hits = [
            intersect(intrinsics.ray(*px), normal, float(normal @ origin))
            for px in pixels
        ]
        if all(hit is not None for hit in hits):
            points = [apply(T_world_cam, hit) for hit in hits]
    if points is None:
        return None
    center, tip = points
    yaw = math.atan2(tip[1] - center[1], tip[0] - center[0])
    # A brick looks the same turned half a turn: keep yaw in [-pi/2, pi/2).
    yaw = (yaw + math.pi / 2) % math.pi - math.pi / 2
    x, y, z = center
    length = 2 * float(np.linalg.norm(tip - center))
    return Pose(area.frame, float(x), float(y), float(z), yaw), length


def find_blocks(
    image: NDArray[np.uint8],
    area: PickArea,
    intrinsics: Intrinsics,
    *,
    depth_mm: NDArray[np.uint16] | None = None,
    T_world_cam: Transform | None = None,
    demo_polygon_world: list | None = None,
    reference: DepthReference | None = None,
) -> list[BrickCandidate]:
    """Brick candidates in the pick area, nearest the image top first.

    The length class comes from the long side in metres when the brick
    can be placed in 3D, otherwise from the image aspect ratio.
    """
    import cv2

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    area_mask = polygon_mask(image.shape[:2], area.corners_px)
    labels = classify_pixels(hsv, area_mask)
    regions = None
    source = "depth"
    if depth_mm is not None:
        regions = depth_regions(depth_mm, intrinsics, area, reference)
    if not regions:
        regions = color_regions(image, area_mask)
        source = "color"
    found = []
    for region in regions:
        for part, color in split_by_color(region, labels):
            ys, xs = np.nonzero(part)
            rect = cv2.minAreaRect(np.column_stack((xs, ys)).astype(np.float32))
            located = _locate(
                rect, part, depth_mm, intrinsics, area, T_world_cam
            )
            pose = None
            length = length_class(rect[1])
            if located is not None:
                pose, long_side_m = located
                if T_world_cam is not None and pose.z > MAX_TOP_M:
                    continue
                length = "long" if long_side_m >= LONG_MIN_M else "short"
            inside = area.contains_px(*rect[0])
            if pose is not None and demo_polygon_world:
                inside = point_in_polygon(demo_polygon_world, (pose.x, pose.y))
            found.append(
                BrickCandidate(
                    center_px=(float(rect[0][0]), float(rect[0][1])),
                    rect_px=rect,
                    color=color,
                    length=length,
                    brick=brick_type(color, length),
                    source=source,
                    pose=pose,
                    in_demo_area=inside,
                )
            )
    return sorted(found, key=lambda c: (c.center_px[1], c.center_px[0]))
