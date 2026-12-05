"""The overhead Survey: tray tags, the pick area and blocks, in world.

``world`` comes from, in order:

1. workspace tags listed in ``[workspace] tags`` (each with its world
   pose; with one tag at the origin, world is that tag's frame),
2. the camera pose saved in ``calibration.json``,
3. the black square: origin at its centre, x along its first edge
   (image top left to top right), z up from the table. Needs depth,
4. none: poses stay in ``cam_overhead``.

Config, in ``station.toml``::

    [workspace]
    tags = [{ id = 0, x = 0.0, y = 0.0, z = 0.0, yaw = 0.0 }]

    [calibration]
    gripper_tag = 5
"""

from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import NDArray

from shalemaro.config import CellConfig
from shalemaro.contracts import Locator, Pose
from shalemaro.orchestrator import Survey
from shalemaro.perception.blocks import BrickCandidate, find_blocks
from shalemaro.perception.frames import (
    Transform,
    apply,
    compose,
    invert,
    kabsch,
    make_transform,
    matrix_to_pose,
    pose_to_matrix,
)
from shalemaro.perception.handeye import Calibration
from shalemaro.perception.intrinsics import Intrinsics
from shalemaro.perception.pick_area import PickArea, locate_pick_area
from shalemaro.perception.tags import (
    TagDetection,
    detect_tags,
    tag_object_points,
)

WORLD = "world"
CAMERA = "overhead"
CAMERA_FRAME = "cam_overhead"
WORLD_FROM_TAGS = "workspace_tags"
WORLD_FROM_CALIBRATION = "calibration"
WORLD_FROM_PICK_AREA = "pick_area"
WORLD_FROM_CAMERA = "camera"


@dataclass
class SurveyResult:
    """Everything one overhead frame gave, for the Survey and the
    overlay."""

    tags: list[TagDetection] = field(default_factory=list)
    tag_poses: dict[int, Pose] = field(default_factory=dict)
    """Every tag seen, in ``frame``."""
    pick_area: PickArea | None = None
    blocks: list[BrickCandidate] = field(default_factory=list)
    T_world_cam: Transform | None = None
    world_source: str = WORLD_FROM_CAMERA
    frame: str = CAMERA_FRAME
    roles: dict[int, str] = field(default_factory=dict)
    """Tag id to the label it carries on the overlay."""
    gripper_tag: int | None = None

    @property
    def survey(self) -> Survey:
        tray_ids = set(self.roles) - {self.gripper_tag}
        return Survey(
            tags={i: p for i, p in self.tag_poses.items() if i in tray_ids},
            pick_area=None if self.pick_area is None else self.pick_area.pose,
            blocks=[
                block
                for index, candidate in enumerate(self.blocks)
                if (block := candidate.block(index)) is not None
            ],
        )

    @property
    def gripper_pose(self) -> Pose | None:
        if self.gripper_tag is None:
            return None
        return self.tag_poses.get(self.gripper_tag)


def workspace_tags(config: CellConfig) -> dict[int, Pose]:
    """World pose of each fixed workspace tag."""
    return {
        int(item["id"]): Pose(
            WORLD,
            float(item.get("x", 0.0)),
            float(item.get("y", 0.0)),
            float(item.get("z", 0.0)),
            float(item.get("yaw", 0.0)),
        )
        for item in config.raw.get("workspace", {}).get("tags", [])
    }


def tag_roles(config: CellConfig) -> dict[int, str]:
    roles = {
        s.tag: s.label
        for s in config.stations
        if s.locator == Locator.TAG and s.tag is not None
    }
    gripper = gripper_tag_id(config)
    if gripper is not None:
        roles[gripper] = "Gripper"
    return roles


def gripper_tag_id(config: CellConfig) -> int | None:
    value = config.raw.get("calibration", {}).get("gripper_tag")
    return None if value is None else int(value)


def world_from_tags(
    detections: list[TagDetection], known: dict[int, Pose], size_m: float
) -> Transform | None:
    """``T_world_cam`` from every seen workspace tag's corners."""
    corners = tag_object_points(size_m)
    cam_points, world_points = [], []
    for tag in detections:
        if tag.id not in known:
            continue
        cam_points.append(apply(tag.T_cam_tag, corners))
        world_points.append(apply(pose_to_matrix(known[tag.id]), corners))
    if not cam_points:
        return None
    return kabsch(np.vstack(cam_points), np.vstack(world_points))


def world_from_pick_area(area: PickArea) -> Transform | None:
    """A world frame on the black square, from its camera-frame corners."""
    if area.corners_world is None:
        return None
    corners = area.corners_world
    origin = corners.mean(axis=0)
    x_axis = corners[1] - corners[0]
    x_axis /= np.linalg.norm(x_axis)
    across = corners[3] - corners[0]
    z_axis = np.cross(x_axis, across)
    z_axis /= np.linalg.norm(z_axis)
    # z up from the table means towards the camera at the origin.
    if z_axis @ origin > 0:
        z_axis = -z_axis
    y_axis = np.cross(z_axis, x_axis)
    T_cam_world = make_transform(
        np.column_stack((x_axis, y_axis, z_axis)), origin
    )
    return invert(T_cam_world)


def analyse_frame(
    color: NDArray[np.uint8],
    depth_mm: NDArray[np.uint16] | None,
    intrinsics: Intrinsics,
    config: CellConfig,
    calibration: Calibration | None = None,
) -> SurveyResult:
    """Tags, the pick area and blocks in one overhead frame."""
    settings = config.raw.get("pick_area", {})
    area_cam = locate_pick_area(
        color, intrinsics, depth_mm=depth_mm, config=settings
    )
    T_world_pick = None if area_cam is None else world_from_pick_area(area_cam)
    stored = (
        None if calibration is None else calibration.T_world_cam.get(CAMERA)
    )
    up_reference = stored if stored is not None else T_world_pick
    detections = detect_tags(
        color,
        intrinsics,
        family=config.tag_family,
        size_m=config.tag_size_m,
        depth_mm=depth_mm,
        up_cam=None if up_reference is None else up_reference[2, :3],
    )
    candidates = (
        (
            WORLD_FROM_TAGS,
            world_from_tags(
                detections, workspace_tags(config), config.tag_size_m
            ),
        ),
        (WORLD_FROM_CALIBRATION, stored),
        (WORLD_FROM_PICK_AREA, T_world_pick),
    )
    source, T_world_cam = next(
        ((name, T) for name, T in candidates if T is not None),
        (WORLD_FROM_CAMERA, None),
    )
    frame = CAMERA_FRAME if T_world_cam is None else WORLD
    area = area_cam
    if area_cam is not None and T_world_cam is not None:
        if area_cam.corners_world is not None:
            area = replace(
                area_cam,
                corners_world=apply(T_world_cam, area_cam.corners_world),
                frame=frame,
            )
        else:
            area = locate_pick_area(
                color,
                intrinsics,
                T_world_cam=T_world_cam,
                world_frame=frame,
                config=settings,
            )
    elif area_cam is not None:
        area = replace(area_cam, frame=frame)
    T_to_frame = T_world_cam if T_world_cam is not None else np.eye(4)
    tag_poses = {
        tag.id: matrix_to_pose(compose(T_to_frame, tag.T_cam_tag), frame)
        for tag in detections
    }
    blocks = []
    if area is not None:
        blocks = find_blocks(
            color,
            area,
            intrinsics,
            depth_mm=depth_mm,
            T_world_cam=T_world_cam,
            demo_polygon_world=settings.get("demo_polygon_world"),
        )
    return SurveyResult(
        tags=detections,
        tag_poses=tag_poses,
        pick_area=area,
        blocks=blocks,
        T_world_cam=T_world_cam,
        world_source=source,
        frame=frame,
        roles=tag_roles(config),
        gripper_tag=gripper_tag_id(config),
    )


def survey_frame(
    color: NDArray[np.uint8],
    depth_mm: NDArray[np.uint16] | None,
    intrinsics: Intrinsics,
    config: CellConfig,
    calibration: Calibration | None = None,
) -> Survey:
    """What ``Cell.survey()`` returns for one overhead frame."""
    return analyse_frame(
        color, depth_mm, intrinsics, config, calibration
    ).survey


TAG_COLOR = (255, 200, 0)
GRIPPER_COLOR = (255, 0, 255)
AREA_COLOR = (0, 0, 255)
BLOCK_COLOR = (0, 255, 0)
OUTSIDE_COLOR = (0, 165, 255)
TEXT_SCALE = 0.45
LINE_PX = 2


def draw_overlay(
    frame: NDArray[np.uint8], result: SurveyResult
) -> NDArray[np.uint8]:
    """A BGR copy with tags (id and role), the pick area and blocks."""
    import cv2

    out = frame.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX

    def label(text: str, at: tuple[float, float], color: tuple) -> None:
        position = (int(at[0]), int(at[1]))
        cv2.putText(out, text, position, font, TEXT_SCALE, (0, 0, 0), 2)
        cv2.putText(out, text, position, font, TEXT_SCALE, color, 1)

    if result.pick_area is not None:
        corners = np.round(result.pick_area.corners_px).astype(np.int32)
        cv2.polylines(out, [corners], True, AREA_COLOR, LINE_PX)
        u, v = corners.min(axis=0)
        label(f"Pick area ({result.world_source})", (u, v - 6), AREA_COLOR)
    for tag in result.tags:
        is_gripper = tag.id == result.gripper_tag
        color = GRIPPER_COLOR if is_gripper else TAG_COLOR
        corners = np.round(tag.corners_px).astype(np.int32)
        cv2.polylines(out, [corners], True, color, LINE_PX)
        role = result.roles.get(tag.id, "")
        u, v = tag.center_px
        label(f"{tag.id} {role}".strip(), (u - 20, v - 30), color)
    for block in result.blocks:
        color = BLOCK_COLOR if block.in_demo_area else OUTSIDE_COLOR
        box = cv2.boxPoints(block.rect_px)
        cv2.polylines(out, [np.round(box).astype(np.int32)], True, color, 1)
        u, v = block.center_px
        label(block.brick, (u + 8, v), color)
    return out
