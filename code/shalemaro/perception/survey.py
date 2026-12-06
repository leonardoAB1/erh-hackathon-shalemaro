"""The overhead Survey: tray tags, the pick area and blocks, in world.

``world`` is the pick-area frame, set by the black tape:

- origin at the interior tape corner nearest the robot base in the image
  (``[pick_area] base_px``),
- x along the interior edge to the next corner clockwise on screen,
- z up from the table plane measured by depth, y = z cross x.

It needs depth. Without depth, or when the square is not seen, the
camera pose saved in ``calibration.json`` (``T_world_cam["overhead"]``)
stands in; with neither, poses stay in ``cam_overhead``. Save
``SurveyResult.T_world_cam`` after a good survey with depth
(``handeye.with_camera``) so the fallback exists.

Config, in ``station.toml``::

    [calibration]
    gripper_tag = 5   # optional
"""

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from shalemaro.bench.paths import DATA_DIR_ENV, REPO_ROOT
from shalemaro.config import CellConfig
from shalemaro.contracts import Locator, Pose
from shalemaro.orchestrator import Survey
from shalemaro.perception.blocks import (
    BrickCandidate,
    DepthReference,
    find_blocks,
    load_reference,
)
from shalemaro.perception.frames import (
    Transform,
    apply,
    compose,
    invert,
    make_transform,
    matrix_to_pose,
)
from shalemaro.perception.handeye import Calibration
from shalemaro.perception.intrinsics import Intrinsics
from shalemaro.perception.pick_area import PickArea, locate_pick_area
from shalemaro.perception.tags import (
    TagDetection,
    detect_tags,
)

WORLD = "world"
CAMERA = "overhead"
CAMERA_FRAME = "cam_overhead"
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


def load_depth_reference(config: CellConfig) -> DepthReference | None:
    """``[pick_area] depth_reference``, relative to the data folder; None
    when unset or not recorded yet."""
    name = config.raw.get("pick_area", {}).get("depth_reference")
    if not name:
        return None
    path = Path(os.environ.get(DATA_DIR_ENV, REPO_ROOT / "data")) / name
    return load_reference(path) if path.exists() else None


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


def world_from_pick_area(area: PickArea) -> Transform | None:
    """``T_world_cam`` from the square's camera-frame corners: origin at
    the first corner, x towards the second, z up from the table."""
    if area.corners_world is None:
        return None
    corners = area.corners_world
    origin = corners[0]
    x_axis = corners[1] - corners[0]
    x_axis /= np.linalg.norm(x_axis)
    across = corners[3] - corners[0]
    z_axis = np.cross(x_axis, across)
    z_axis /= np.linalg.norm(z_axis)
    # z up from the table means towards the camera, at the camera origin.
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
    reference: DepthReference | None = None,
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
    candidates = (
        (WORLD_FROM_PICK_AREA, T_world_pick),
        (WORLD_FROM_CALIBRATION, stored),
    )
    source, T_world_cam = next(
        ((name, T) for name, T in candidates if T is not None),
        (WORLD_FROM_CAMERA, None),
    )
    detections = detect_tags(
        color,
        intrinsics,
        family=config.tag_family,
        size_m=config.tag_size_m,
        depth_mm=depth_mm,
        up_cam=None if T_world_cam is None else T_world_cam[2, :3],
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
            reference=reference,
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
    reference: DepthReference | None = None,
) -> Survey:
    """What ``Cell.survey()`` returns for one overhead frame."""
    return analyse_frame(
        color, depth_mm, intrinsics, config, calibration, reference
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
        text = block.color
        brick = block.fallback_brick
        if brick is not None:
            text = f"{text} ({brick})"
        label(text, (u + 8, v), color)
    return out
