"""Sasank's classical pick and place as skills the station can swap in.

``classical.pick`` (depth pick with a taught pick map) and
``policy.place_bin`` (drop into the plate found by its AprilTag) are
scripts: they open the SO-101 driver themselves, in its ``degrees`` unit,
and block while the arm moves. Here only their planning is reused: the
detection, the pick map and ``place_bin.plan`` run in the skill's planning
thread, and the joint targets they return go through the station's
``ArmCommander`` (Studio's targets control) one poll at a time, like the
IK skills. So they start fast, report progress, and ``cancel`` holds the
arm at any moment. Their own files stay untouched.

Joint values cross between units with ``DriverUnits``: the station runs
the arm in Studio's unit (``normalized`` by default), the scripts plan in
driver degrees. The conversion is the same calibration, so their geometry
holds exactly as when they drive the arm themselves.

Differences from running the scripts: the motion is the IK skills' speed
limited ramp, not their minimum-jerk path, and the gripper values come
from ``[arm.gripper]`` in station.toml.
"""

import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from shalemaro.contracts import FailReason, StationRole, Strategy
from shalemaro.policy.arm import ArmCommander
from shalemaro.policy.ik_skill import (
    GRIP_SETTLE_S,
    LIFT_HEIGHT_M,
    RISE_TOL_M,
    PlanError,
    Waypoint,
    _WaypointSkill,
)
from shalemaro.policy.joints import (
    DEGREES,
    NORMALIZED,
    SUFFIX,
    GripperSettings,
    JointMap,
)
from shalemaro.policy.kinematics import ARM_JOINTS
from shalemaro.skills import (
    GRASPED,
    RUNNING,
    CycleContext,
    SkillState,
    SkillStatus,
    failed,
)

GRIPPER = "gripper.pos"
DEPTH_PICK = "depth_pick"
PLACE_BIN = "place_bin"
SKILL_ALIASES = {"depth-pick": DEPTH_PICK, "place-bin": PLACE_BIN}
"""Candidate names in station.toml that name a skill without ``skill``."""
GOOD, BAD = "good", "bad"
"""Plate names in ``place_bin``'s saved positions."""
BIN_OF_ROLE = {
    StationRole.GOOD_TRAY: GOOD,
    StationRole.BAD_TRAY: BAD,
    StationRole.DEFECT_TRAY: BAD,
}
HOME = "home"
"""Taught pose in the pick map: arm out of the overhead camera's view."""
CLEAR_VIEW = "clear_view"
"""Label of the move home before the depth pick looks for a brick."""
HOME_TOL = 3.0
"""Station units: a body joint this close to home is already there."""
RISE = "clear"
"""Label of the straight-up move before going home, as the IK skills'."""
CLEAR_HEIGHT_M = LIFT_HEIGHT_M
"""Tip height above the table to rise to when no home pose is taught, or
the home height is out of reach straight up."""
DROP = "drop"
ABOVE = "above"
UP = "up"
REST = "rest"
"""``place_bin``'s last waypoint: the pose the pick policy starts from."""
BRICK_SEP = "_"
"""Brick names are ``<color>_<shape>``, as in ``red_short``."""
OVERHEAD_SOURCE = "studio"
"""Read Studio's shared overhead stream; Studio keeps the camera."""

Frames = Callable[[], tuple[np.ndarray, np.ndarray]]
"""The overhead ``(rgb, depth_mm)`` frame, aligned."""
Detect = Callable[[np.ndarray, np.ndarray], list]
"""Bricks in a frame, largest first (``classical.detect.Brick``)."""
Spots = Callable[[], dict[str, np.ndarray]]
"""Saved plate (and pick area) positions in base, metres."""
Planner = Callable[[Any, np.ndarray, dict, str], list]
"""``place_bin`` waypoints: ``(name, 5 arm joints in driver degrees)``."""


class DriverUnits:
    """Station joint units to the SO-101 driver's degrees and back.

    Both come from the same calibrated tick range, so the conversion has
    no sign or trim: those belong to the URDF, which the scripts use in
    their own way. The gripper is 0..100 in both units.
    """

    def __init__(self, maps: Mapping[str, tuple[JointMap, JointMap]]):
        missing = [j for j in ARM_JOINTS if j not in maps]
        if missing:
            raise ValueError(f"no calibration for {missing}")
        self.maps = dict(maps)

    @classmethod
    def from_config(cls, arm: Mapping) -> "DriverUnits":
        """From the ``[arm]`` section of ``station.toml``."""
        unit = arm.get("unit", NORMALIZED)
        maps = {}
        for name, cal in arm.get("joints", {}).items():
            if name not in ARM_JOINTS:
                continue
            low, high = cal["range_min"], cal["range_max"]
            maps[name] = (
                JointMap.from_calibration(low, high, unit=unit),
                JointMap.from_calibration(low, high, unit=DEGREES),
            )
        return cls(maps)

    def to_driver(self, joints: Mapping[str, float]) -> np.ndarray:
        """Five arm joints in driver degrees, then the gripper."""
        arm = []
        for j in ARM_JOINTS:
            station, driver = self.maps[j]
            arm.append(driver.to_robot(station.to_rad(joints[j + SUFFIX])))
        return np.array([*arm, joints.get(GRIPPER, 0.0)], float)

    def to_station(self, q: Sequence[float]) -> dict[str, float]:
        """Arm joint targets (the first five values) in station units."""
        out = {}
        for j, value in zip(ARM_JOINTS, q, strict=False):
            station, driver = self.maps[j]
            out[j + SUFFIX] = float(station.to_robot(driver.to_rad(value)))
        return out


def _body(joints: Mapping[str, float]) -> dict[str, float]:
    return {k: v for k, v in joints.items() if k != GRIPPER}


class _GripChecks:
    gripper: GripperSettings

    def _held(self, measured: dict[str, float]) -> SkillStatus | None:
        if measured[GRIPPER] < self.gripper.empty:
            return failed(FailReason.NO_GRASP, "gripper closed empty")
        return None

    def _still_held(self, measured: dict[str, float]) -> SkillStatus | None:
        if measured[GRIPPER] < self.gripper.empty:
            return failed(FailReason.BLOCK_LOST, "block dropped")
        return None


def overhead_frames(serial: str | None = None) -> tuple:
    """One aligned frame from Studio's overhead stream (``rgb``, depth)."""
    from shalemaro.classical.camera import OVERHEAD_SERIAL, Overhead

    with Overhead(OVERHEAD_SOURCE, serial or OVERHEAD_SERIAL) as camera:
        return camera.grab()


def detect_in_square(rgb: np.ndarray, depth: np.ndarray) -> list:
    """Sasank's brick detection inside the black workspace square."""
    from shalemaro.classical.detect import detect_bricks, workspace_mask

    return detect_bricks(rgb, depth, workspace_mask(rgb))


def brick_color(brick: str | None) -> str | None:
    """The detector's colour word of a brick type, or None for any."""
    from shalemaro.classical.instruction import COLORS

    color = (brick or "").split(BRICK_SEP)[0]
    return color if color in COLORS else None


class DepthPickSkill(_GripChecks, _WaypointSkill):
    """Pick with the overhead depth and the taught pick map.

    Goes to the map's home pose first if it is not there (the arm must be
    out of view), then detects the bricks, takes the one of the block's
    colour (any, if none matches) inside the taught area and moves:
    hover, descend, close (grasp checked), lift, then the inspect pose.
    Taking over with the block already in the jaws, it closes, goes home
    and to inspect. Before going home with the tip low, it rises straight
    up first (to the home pose's height), so a held block is not dragged
    across the table.

    Heights use Sasank's convention: URDF radians are the driver degrees
    of the arm joints, as in ``place_bin``.
    """

    name = DEPTH_PICK
    strategy = Strategy.VISION

    def __init__(
        self,
        arm: ArmCommander,
        units: DriverUnits,
        inspect: Mapping[str, float] | None = None,
        gripper: GripperSettings | None = None,
        map_path: Path | None = None,
        frames: Frames | None = None,
        detect: Detect | None = None,
        kinematics: Any = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(arm, clock)
        self.units = units
        self.kinematics = kinematics
        self.inspect = dict(inspect) if inspect else None
        self.gripper = gripper or GripperSettings()
        self.map_path = map_path
        self.frames = frames or overhead_frames
        self.detect = detect or detect_in_square
        self._ctx: CycleContext | None = None
        self._homed = False

    def start(self, ctx: CycleContext) -> None:
        self._ctx = ctx
        self._homed = False
        super().start(ctx)

    def poll(self) -> SkillStatus:
        status = super().poll()
        waypoints = self.motion.waypoints
        cleared = waypoints and waypoints[-1].label == CLEAR_VIEW
        done = status.state is SkillState.DONE
        if done and cleared and self._ctx is not None:
            # Home reached: plan the pick from a clear view.
            self._homed = True
            _WaypointSkill.start(self, self._ctx)
            return RUNNING
        return status

    def _pick_map(self) -> Any:
        from shalemaro.classical.pick import MAP_FILE
        from shalemaro.classical.pick_map import PickMap

        path = self.map_path or MAP_FILE
        if not path.exists():
            raise PlanError(
                FailReason.ERROR,
                f"no pick map at {path}: teach it with "
                "python -m shalemaro.classical.pick teach",
            )
        return PickMap.load(path)

    def _station(self, q: Sequence[float], grip: float) -> dict[str, float]:
        return {**self.units.to_station(q), GRIPPER: grip}

    def _at(self, joints: Mapping[str, float], pose: Mapping) -> bool:
        return all(
            abs(joints[j] - pose[j]) <= HOME_TOL
            for j in pose
            if j != GRIPPER and j in joints
        )

    def _kinematics(self) -> Any:
        if self.kinematics is None:
            from shalemaro.policy.kinematics import Kinematics

            self.kinematics = Kinematics()
        return self.kinematics

    def _urdf(self, q_deg: Sequence[float]) -> np.ndarray:
        return np.radians(np.asarray(q_deg, float)[: len(ARM_JOINTS)])

    def _rise(
        self, joints: Mapping[str, float], home: Sequence[float] | None
    ) -> Waypoint | None:
        """Straight up from where the tip is, keeping the jaws' angle, to
        the home pose's height; None when high enough or out of reach."""
        kin = self._kinematics()
        q = self._urdf(self.units.to_driver(joints))
        pose = kin.fk(q)
        heights = [CLEAR_HEIGHT_M]
        if home is not None:
            heights.insert(0, float(kin.fk(self._urdf(home))[2, 3]))
        if pose[2, 3] > max(heights) - RISE_TOL_M:
            return None
        for z in heights:
            if pose[2, 3] > z - RISE_TOL_M:
                continue
            target = pose.copy()
            target[2, 3] = z
            sol = kin.solve(target, seed=q)
            if sol is not None:
                up = self.units.to_station(np.degrees(sol.q))
                return Waypoint({**up, GRIPPER: joints[GRIPPER]}, RISE)
        return None

    def plan(
        self, ctx: CycleContext, joints: dict[str, float]
    ) -> list[Waypoint]:
        from shalemaro.classical.pick import choose

        pm = self._pick_map()
        g = self.gripper
        home = pm.poses.get(HOME)
        home_targets = (
            self._station(home, joints[GRIPPER]) if home is not None else None
        )
        if ctx.extras.get(GRASPED) and joints[GRIPPER] > g.empty:
            return self._finish_held(joints, home, home_targets)
        if (
            not self._homed
            and home_targets is not None
            and not self._at(joints, home_targets)
        ):
            rise = self._rise(joints, home)
            return [
                *([rise] if rise is not None else []),
                Waypoint(home_targets, CLEAR_VIEW),
            ]
        rgb, depth = self.frames()
        bricks = self.detect(rgb, depth)
        color = brick_color(ctx.block.brick if ctx.block else None)
        brick = choose(bricks, color, pm) or choose(bricks, None, pm)
        if brick is None:
            raise PlanError(
                FailReason.NOT_SEEN,
                f"no brick in the taught area ({len(bricks)} seen)",
            )
        try:
            hover_q, grasp_q = pm.predict(
                brick.center, brick.yaw_deg, brick.is_square
            )
        except ValueError as error:
            raise PlanError(FailReason.ERROR, str(error)) from error
        hover = self.units.to_station(hover_q)
        grasp = self.units.to_station(grasp_q)
        opened, closed = {GRIPPER: g.open}, {GRIPPER: g.close}
        waypoints = [
            Waypoint({**hover, GRIPPER: joints[GRIPPER]}, "hover"),
            Waypoint({**hover, **opened}, "open", GRIP_SETTLE_S),
            Waypoint({**grasp, **opened}, "descend"),
            Waypoint({**grasp, **closed}, "close", GRIP_SETTLE_S, self._held),
            Waypoint({**hover, **closed}, "lift", 0.0, self._held),
        ]
        if self.inspect is not None:
            waypoints.append(
                Waypoint(
                    {**self.inspect, **closed},
                    "inspect",
                    0.0,
                    self._still_held,
                )
            )
        return waypoints

    def _finish_held(
        self,
        joints: dict[str, float],
        home_deg: Sequence[float] | None,
        home: dict[str, float] | None,
    ) -> list[Waypoint]:
        closed = {GRIPPER: self.gripper.close}
        waypoints = [
            Waypoint(
                {**_body(joints), **closed}, "close", GRIP_SETTLE_S, self._held
            )
        ]
        rise = self._rise(joints, home_deg)
        if rise is not None:
            rise.targets.update(closed)
            rise.check = self._held
            waypoints.append(rise)
        if home is not None:
            waypoints.append(
                Waypoint({**home, **closed}, HOME, 0.0, self._held)
            )
        if self.inspect is not None:
            waypoints.append(
                Waypoint(
                    {**self.inspect, **closed},
                    "inspect",
                    0.0,
                    self._still_held,
                )
            )
        return waypoints


def saved_spots() -> dict[str, np.ndarray]:
    """Plate positions ``place_bin`` saved, keyed ``good``, ``bad`` (and
    ``pick`` in its newer version). Never scans: the camera is Studio's.
    """
    from shalemaro.policy import place_bin

    rescan = "python -m shalemaro.policy.place_bin --rescan"
    if hasattr(place_bin, "load_spots"):
        if not place_bin.SPOTS_FILE.exists():
            raise PlanError(
                FailReason.NOT_SEEN, f"no saved plates: run {rescan}"
            )
        return place_bin.load_spots(False)
    if not place_bin.PLATES_FILE.exists():
        raise PlanError(FailReason.NOT_SEEN, f"no saved plates: run {rescan}")
    plates = place_bin.load_plates(False)
    tags = {GOOD: place_bin.GOOD_TAG, BAD: place_bin.BAD_TAG}
    return {name: plates[tag] for name, tag in tags.items() if tag in plates}


def plan_bin(
    kinematics: Any, q_deg: np.ndarray, spots: dict, bin_name: str
) -> list:
    """``place_bin.plan`` in either version: lift, above, drop (and up,
    home in the newer one)."""
    from shalemaro.policy import place_bin

    if hasattr(place_bin, "load_spots"):
        return place_bin.plan(kinematics, q_deg, spots, bin_name)
    return place_bin.plan(kinematics, q_deg, spots[bin_name])


class PlaceBinSkill(_GripChecks, _WaypointSkill):
    """Drop the held block into the plate of the target tray.

    Squeezes first: jaws closed on nothing fail the step as a lost block
    before the arm moves. Then ``place_bin``'s path (lift, above, drop),
    opening at the drop, back up, and above the pick area when its
    version plans that.
    """

    name = PLACE_BIN
    strategy = Strategy.IK

    def __init__(
        self,
        arm: ArmCommander,
        units: DriverUnits,
        gripper: GripperSettings | None = None,
        spots: Spots | None = None,
        planner: Planner | None = None,
        kinematics: Any = None,
        clock: Callable[[], float] = time.monotonic,
        home: Mapping[str, float] | None = None,
    ) -> None:
        super().__init__(arm, clock)
        self.units = units
        self.gripper = gripper or GripperSettings()
        self.home = _body(home) if home else None
        """The taught ``[poses.home]``: the rest waypoint ends exactly there,
        so the cycle's Home step does not move the arm again."""
        self.spots = spots or saved_spots
        self.planner = planner or plan_bin
        self.kinematics = kinematics

    def _held(self, measured: dict[str, float]) -> SkillStatus | None:
        if measured[GRIPPER] < self.gripper.empty:
            return failed(FailReason.BLOCK_LOST, "nothing in the jaws")
        return None

    def plan(
        self, ctx: CycleContext, joints: dict[str, float]
    ) -> list[Waypoint]:
        role = ctx.station.role if ctx.station else None
        bin_name = BIN_OF_ROLE.get(role) if role else None
        if bin_name is None:
            raise PlanError(FailReason.ERROR, f"no plate for {role}")
        spots = self.spots()
        if bin_name not in spots:
            raise PlanError(
                FailReason.NOT_SEEN,
                f"no saved position of the {bin_name} plate",
            )
        if self.kinematics is None:
            from shalemaro.policy.kinematics import Kinematics

            self.kinematics = Kinematics()
        try:
            path = self.planner(
                self.kinematics, self.units.to_driver(joints), spots, bin_name
            )
        except (RuntimeError, KeyError) as error:
            raise PlanError(FailReason.OUT_OF_REACH, str(error)) from error
        g = self.gripper
        closed, opened = {GRIPPER: g.close}, {GRIPPER: g.open}
        waypoints = [
            Waypoint(
                {**_body(joints), **closed},
                "squeeze",
                GRIP_SETTLE_S,
                self._held,
            )
        ]
        grip, above = closed, None
        names = [name for name, _ in path]
        for name, arm in path:
            targets = self.units.to_station(arm)
            check = self._still_held if grip is closed else None
            if name == REST:  # the pick policy starts with the jaws closed
                grip, check = closed, None
                if self.home:
                    targets = dict(self.home)
            waypoints.append(Waypoint({**targets, **grip}, name, 0.0, check))
            if name == ABOVE:
                above = targets
            if name == DROP:
                waypoints.append(
                    Waypoint({**targets, **opened}, "open", GRIP_SETTLE_S)
                )
                grip = opened
        if DROP in names and UP not in names and above is not None:
            waypoints.append(Waypoint({**above, **opened}, UP))
        return waypoints


def classical_skill(
    name: str,
    arm: ArmCommander,
    arm_config: Mapping,
    inspect: Mapping[str, float] | None = None,
    options: Mapping | None = None,
    home: Mapping[str, float] | None = None,
) -> Any:
    """The classical skill ``name`` (``depth_pick``, ``place_bin``) on the
    station's arm, for the model registry.

    Raises:
        ValueError: An unknown skill name.
    """
    skill = SKILL_ALIASES.get(name, name)
    options = options or {}
    units = DriverUnits.from_config(arm_config)
    gripper = GripperSettings.from_config(arm_config)
    if skill == DEPTH_PICK:
        map_path = options.get("pick_map")
        return DepthPickSkill(
            arm,
            units,
            inspect,
            gripper,
            Path(map_path).expanduser() if map_path else None,
        )
    if skill == PLACE_BIN:
        return PlaceBinSkill(arm, units, gripper, home=home)
    known = ", ".join((DEPTH_PICK, PLACE_BIN))
    raise ValueError(f"no classical skill {name!r} ({known})")
