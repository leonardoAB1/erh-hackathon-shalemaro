"""Classical skills: IK pick, IK place and taught poses.

They are the fallbacks of the learned policies (see ``supervisor``). Each
one plans joint-space waypoints in a background thread started by
``start``, then steps through them in ``poll``: the commanded setpoint
moves towards the next waypoint at a speed limit, so every call returns
at once. ``cancel`` holds the arm and drops a plan still in progress.

Every plan starts from the joints the arm has now, not from home, so a
skill can take over from a learned policy at any moment. A pick that
takes over with the block already in the jaws (``GRASPED`` in the
context's extras) closes, lifts and goes to the inspect pose; an arm low
over the table rises first.

Poses arrive in the ``world`` frame and are moved into the robot base with
``T_base_world`` (from the hand-eye calibration). Poses already in
``base`` are used as they are.
"""

import math
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from shalemaro.contracts import BASE, WORLD, FailReason, Pose, Strategy
from shalemaro.policy.arm import ArmCommander
from shalemaro.policy.joints import ArmJoints, GripperSettings
from shalemaro.policy.kinematics import (
    IK_SEEDS,
    IK_TILT_SEEDS,
    JAW_AXIS,
    Kinematics,
)
from shalemaro.skills import (
    DONE,
    GRASPED,
    RUNNING,
    CycleContext,
    SkillState,
    SkillStatus,
    failed,
)

GRIPPER = "gripper.pos"
DEVICE = "CPU"
UP = np.array([0.0, 0.0, 1.0])
PLANNING = "planning"

JOINT_SPEED = 30.0
"""Robot units per second for body joints (normalized: about 30 deg/s)."""
GRIPPER_SPEED = 60.0
"""Robot units per second for the gripper."""
MAX_DT_S = 0.2
"""Longest time step one poll may move the setpoint by, so a late poll
does not jump."""
ARRIVE_TOL = 3.0
"""Robot units: a body joint this close to its waypoint has arrived."""
ARRIVE_TIMEOUT_S = 2.0
"""After the setpoint reaches a waypoint, wait at most this long for the
joints; then go on (the servos may sag under load)."""
GRIP_SETTLE_S = 0.6
"""Time for the jaws to open or close."""

APPROACH_HEIGHT_M = 0.06
"""Pre-grasp height above the grasp point."""
GRASP_Z_OFFSET_M = 0.0
"""Grasp point above the block pose's z (the block's centre)."""
LIFT_HEIGHT_M = 0.08
"""Lift above the grasp point once the block is held."""
APPROACH_MAX_TILT_RAD = 0.7
"""Above the table (pre-grasp, lift, drop) the jaws may lean outwards up
to this much; the wrist cannot point straight down from high up."""
GRASP_MAX_TILT_RAD = 0.15
"""At the grasp itself the jaws stay close to vertical."""
GRASP_YAW_OFFSET_RAD = math.pi / 2
RISE_TOL_M = 0.01
"""A tip this far or more below a safe height rises straight up first."""
"""A block's yaw is its long axis; the jaws close across it."""

DROP_OFFSET_M = (0.0, 0.0, 0.0)
"""Drop point in the tray's frame (x, y along the tray, z up)."""
DROP_ABOVE_M = 0.08
"""Height above the drop point to arrive at and retreat to."""
DROP_DESCEND_M = 0.03
"""How far to go down from above before opening."""

HOVER_HEIGHT_M = 0.04
"""The hover test's height above its target."""
HOVER_HOLD_S = 3.0
"""How long the hover test holds above the target."""


@dataclass
class Waypoint:
    targets: dict[str, float]
    """Every joint, robot units."""
    label: str
    settle_s: float = 0.0
    """Wait after arrival, for the gripper."""
    check: Callable[[dict[str, float]], SkillStatus | None] | None = None
    """Run once settled with the measured joints; a status ends the
    skill."""


class Motion:
    """Steps through waypoints with a speed limit, one poll at a time."""

    def __init__(
        self,
        arm: ArmCommander,
        clock: Callable[[], float] = time.monotonic,
        joint_speed: float = JOINT_SPEED,
        gripper_speed: float = GRIPPER_SPEED,
    ) -> None:
        self.arm = arm
        self.clock = clock
        self.joint_speed = joint_speed
        self.gripper_speed = gripper_speed
        self.waypoints: list[Waypoint] = []
        self.index = 0
        self.setpoint: dict[str, float] = {}
        self.label = ""
        self._last = 0.0
        self._reached_at: float | None = None
        self._settled_at: float | None = None

    def begin(self, start: Mapping[str, float], waypoints: list[Waypoint]):
        self.waypoints = waypoints
        self.index = 0
        self.setpoint = dict(start)
        self._last = self.clock()
        self._reached_at = None
        self._settled_at = None
        self.label = waypoints[0].label if waypoints else ""

    @property
    def finished(self) -> bool:
        return self.index >= len(self.waypoints)

    def poll(self) -> SkillStatus:
        if self.finished:
            return DONE
        now = self.clock()
        dt = min(max(now - self._last, 0.0), MAX_DT_S)
        self._last = now
        wp = self.waypoints[self.index]
        self.label = wp.label
        reached = self._advance(wp.targets, dt)
        self.arm.send_targets(dict(self.setpoint))
        if not reached:
            return RUNNING
        if self._reached_at is None:
            self._reached_at = now
        measured = self.arm.read_joints()
        if measured is None:
            return RUNNING
        if self._settled_at is None:
            arrived = all(
                abs(measured[j] - wp.targets[j]) <= ARRIVE_TOL
                for j in wp.targets
                if j != GRIPPER and j in measured
            )
            if not arrived and now - self._reached_at < ARRIVE_TIMEOUT_S:
                return RUNNING
            self._settled_at = now
        if now - self._settled_at < wp.settle_s:
            return RUNNING
        if wp.check is not None:
            status = wp.check(measured)
            if status is not None:
                self.index = len(self.waypoints)
                return status
        self.index += 1
        self._reached_at = None
        self._settled_at = None
        return DONE if self.finished else RUNNING

    def _advance(self, targets: Mapping[str, float], dt: float) -> bool:
        """Move the setpoint towards ``targets``; True once it is there."""
        reached = True
        for name, goal in targets.items():
            speed = self.gripper_speed if name == GRIPPER else self.joint_speed
            current = self.setpoint.get(name, goal)
            step = speed * dt
            delta = goal - current
            if abs(delta) <= step:
                self.setpoint[name] = goal
            else:
                self.setpoint[name] = current + math.copysign(step, delta)
                reached = False
        return reached


def to_base(pose: Pose, T_base_world: np.ndarray | None) -> Pose | None:
    """A pose in the robot base frame, or None if it cannot be moved."""
    if pose.frame == BASE:
        return pose
    if pose.frame != WORLD or T_base_world is None:
        return None
    p = T_base_world @ np.array([pose.x, pose.y, pose.z, 1.0])
    yaw = pose.yaw + math.atan2(T_base_world[1, 0], T_base_world[0, 0])
    return Pose(BASE, float(p[0]), float(p[1]), float(p[2]), yaw)


class _WaypointSkill:
    """Shared start, poll and cancel over a ``Motion``."""

    name = ""
    strategy = Strategy.IK
    device = DEVICE

    def __init__(
        self,
        arm: ArmCommander,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.arm = arm
        self.motion = Motion(arm, clock)
        self._status: SkillStatus | None = None
        self._running = False
        self._lock = threading.Lock()
        self._generation = 0
        self._planning = False
        self._planned: list[Waypoint] | SkillStatus | None = None
        self._start_joints: dict[str, float] = {}
        self._thread: threading.Thread | None = None

    @property
    def phase(self) -> str:
        """The waypoint it is heading for, for the HMI."""
        return PLANNING if self._planning else self.motion.label

    def start(self, ctx: CycleContext) -> None:
        """Read the joints and plan in a background thread; returns at
        once. ``poll`` reports RUNNING until the plan is ready."""
        with self._lock:
            self._generation += 1
            generation = self._generation
            self._status = None
            self._planned = None
            self._running = False
            self._planning = False
        joints = self.arm.read_joints()
        if joints is None:
            self._status = failed(FailReason.ERROR, "no joint reading")
            return
        self._start_joints = dict(joints)
        self._running = True
        self._planning = True
        self._thread = threading.Thread(
            target=self._plan_in_background,
            args=(generation, ctx, dict(joints)),
            name=f"{self.name}-plan",
            daemon=True,
        )
        self._thread.start()

    def _plan_in_background(
        self, generation: int, ctx: CycleContext, joints: dict[str, float]
    ) -> None:
        try:
            result: list[Waypoint] | SkillStatus = self.plan(ctx, joints)
        except PlanError as err:
            result = failed(err.reason, str(err))
        except Exception as err:  # noqa: BLE001 - reported as a failure
            result = failed(FailReason.ERROR, f"planning failed: {err}")
        with self._lock:
            # A plan for a cancelled or restarted run is dropped.
            if generation == self._generation:
                self._planned = result

    def wait_planned(self, timeout: float | None = None) -> bool:
        """Block until the plan is ready (for tests and tools only)."""
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
            return not thread.is_alive()
        return True

    def plan(
        self, ctx: CycleContext, joints: dict[str, float]
    ) -> list[Waypoint]:
        raise NotImplementedError

    def poll(self) -> SkillStatus:
        if self._status is not None:
            return self._status
        if not self._running:
            return failed(FailReason.CANCELLED)
        if self._planning:
            with self._lock:
                planned = self._planned
            if planned is None:
                return RUNNING
            self._planning = False
            if isinstance(planned, SkillStatus):
                self._running = False
                self._status = planned
                return planned
            self.motion.begin(self._start_joints, planned)
        status = self.motion.poll()
        if status.state is not SkillState.RUNNING:
            self._running = False
            self._status = status
        return status

    def cancel(self) -> None:
        """Hold the arm where it is and drop any plan in progress. Safe at
        any time."""
        with self._lock:
            self._generation += 1
            self._planned = None
        self.arm.hold()
        if self._running:
            self._status = failed(FailReason.CANCELLED)
        self._running = False
        self._planning = False


class PlanError(Exception):
    def __init__(self, reason: FailReason, detail: str) -> None:
        super().__init__(detail)
        self.reason = reason


class _IkSkill(_WaypointSkill):
    kinematics: Kinematics
    joints: ArmJoints

    def _tip(self, joints: Mapping[str, float]) -> tuple[np.ndarray, float]:
        """Tip position in base and its jaw yaw, from the measured joints."""
        pose = self.kinematics.fk(self.joints.to_radians(joints))
        jaw = pose[:3, JAW_AXIS]
        return pose[:3, 3], math.atan2(jaw[1], jaw[0])

    def _rise(
        self, label: str, joints: Mapping[str, float], z: float
    ) -> Waypoint | None:
        """Straight up from where the tip is to height ``z`` in base, or
        None when it is high enough or that is out of reach (the next
        waypoint then goes there directly)."""
        tip, yaw = self._tip(joints)
        if tip[2] > z - RISE_TOL_M:
            return None
        sol = self.kinematics.solve_top_down(
            np.array([tip[0], tip[1], z]),
            yaw,
            self.joints.to_radians(joints),
            APPROACH_MAX_TILT_RAD,
            IK_TILT_SEEDS,
        )
        if sol is None:
            return None
        target = self.joints.to_robot(sol.q)
        return Waypoint({**target, GRIPPER: joints[GRIPPER]}, label)

    def _solve(
        self,
        label: str,
        point: np.ndarray,
        yaw: float,
        seed: np.ndarray,
        max_tilt: float,
        seeds: int = IK_TILT_SEEDS,
    ) -> np.ndarray:
        sol = self.kinematics.solve_top_down(point, yaw, seed, max_tilt, seeds)
        if sol is None:
            raise PlanError(FailReason.OUT_OF_REACH, f"{label} unreachable")
        return sol.q


class IkPickSkill(_IkSkill):
    """Pick a block by IK and present it at the taught inspect pose.

    From wherever the arm is: up first if the tip is low, pre-grasp
    above the block, open, descend, close, check the grasp, lift, then
    the inspect pose with the jaws kept closed. Taking over with the
    block already in the jaws, it closes, lifts and goes to inspect.
    """

    name = "ik_pick"
    strategy = Strategy.IK

    def __init__(
        self,
        arm: ArmCommander,
        kinematics: Kinematics,
        joints: ArmJoints,
        inspect: Mapping[str, float],
        T_base_world: np.ndarray | None = None,
        gripper: GripperSettings | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(arm, clock)
        self.kinematics = kinematics
        self.joints = joints
        self.inspect = dict(inspect)
        self.T_base_world = T_base_world
        self.gripper = gripper or GripperSettings()

    def plan(
        self, ctx: CycleContext, joints: dict[str, float]
    ) -> list[Waypoint]:
        if ctx.extras.get(GRASPED) and joints[GRIPPER] > self.gripper.empty:
            return self._finish_held(ctx, joints)
        target = ctx.target or (ctx.block.pose if ctx.block else None)
        if target is None:
            raise PlanError(FailReason.ERROR, "no block pose")
        pose = to_base(target, self.T_base_world)
        if pose is None:
            raise PlanError(
                FailReason.ERROR, f"cannot move {target.frame} to base"
            )
        yaw = pose.yaw + GRASP_YAW_OFFSET_RAD
        grasp = np.array([pose.x, pose.y, pose.z + GRASP_Z_OFFSET_M])
        # The grasp first, straight down; the waypoints above start from it.
        down_q = self._solve(
            "grasp",
            grasp,
            yaw,
            self.joints.to_radians(joints),
            GRASP_MAX_TILT_RAD,
            IK_SEEDS,
        )
        pre_q = self._solve(
            "pre_grasp",
            grasp + UP * APPROACH_HEIGHT_M,
            yaw,
            down_q,
            APPROACH_MAX_TILT_RAD,
        )
        lift_q = self._solve(
            "lift",
            grasp + UP * LIFT_HEIGHT_M,
            yaw,
            down_q,
            APPROACH_MAX_TILT_RAD,
        )
        pre, down, lift = (
            self.joints.to_robot(q) for q in (pre_q, down_q, lift_q)
        )
        g = self.gripper
        closed = {GRIPPER: g.close}
        inspect = {**self.inspect, **closed}
        clear = self._rise("clear", joints, grasp[2] + APPROACH_HEIGHT_M)
        return [
            *([clear] if clear is not None else []),
            Waypoint({**pre, GRIPPER: joints[GRIPPER]}, "pre_grasp"),
            Waypoint({**pre, GRIPPER: g.open}, "open", GRIP_SETTLE_S),
            Waypoint({**down, GRIPPER: g.open}, "descend"),
            Waypoint({**down, **closed}, "close", GRIP_SETTLE_S, self._held),
            Waypoint({**lift, **closed}, "lift", 0.0, self._held),
            Waypoint(inspect, "inspect", 0.0, self._still_held),
        ]

    def _finish_held(
        self, ctx: CycleContext, joints: dict[str, float]
    ) -> list[Waypoint]:
        """The block is already in the jaws: close them where the arm is,
        lift, then the inspect pose."""
        body = {k: v for k, v in joints.items() if k != GRIPPER}
        closed = {GRIPPER: self.gripper.close}
        tip, _ = self._tip(joints)
        lift_z = tip[2] + LIFT_HEIGHT_M
        target = ctx.target or (ctx.block.pose if ctx.block else None)
        pose = to_base(target, self.T_base_world) if target else None
        if pose is not None:
            lift_z = pose.z + GRASP_Z_OFFSET_M + LIFT_HEIGHT_M
        lift = self._rise("lift", joints, lift_z)
        waypoints = [
            Waypoint({**body, **closed}, "close", GRIP_SETTLE_S, self._held)
        ]
        if lift is not None:
            lift.targets.update(closed)
            lift.check = self._held
            waypoints.append(lift)
        waypoints.append(
            Waypoint(
                {**self.inspect, **closed}, "inspect", 0.0, self._still_held
            )
        )
        return waypoints

    def _held(self, measured: dict[str, float]) -> SkillStatus | None:
        if measured[GRIPPER] < self.gripper.empty:
            return failed(FailReason.NO_GRASP, "gripper closed empty")
        return None

    def _still_held(self, measured: dict[str, float]) -> SkillStatus | None:
        if measured[GRIPPER] < self.gripper.empty:
            return failed(FailReason.BLOCK_LOST, "block dropped")
        return None


class IkPlaceSkill(_IkSkill):
    """Drop the held block on the target tray, from wherever the arm is.

    Up first if the tip is below the drop height, then above the drop
    point (the tray pose plus ``drop_offset``), down a little, open, back
    up.
    """

    name = "ik_place"
    strategy = Strategy.IK

    def __init__(
        self,
        arm: ArmCommander,
        kinematics: Kinematics,
        joints: ArmJoints,
        T_base_world: np.ndarray | None = None,
        gripper: GripperSettings | None = None,
        drop_offset: tuple[float, float, float] = DROP_OFFSET_M,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(arm, clock)
        self.kinematics = kinematics
        self.joints = joints
        self.T_base_world = T_base_world
        self.gripper = gripper or GripperSettings()
        self.drop_offset = drop_offset

    def plan(
        self, ctx: CycleContext, joints: dict[str, float]
    ) -> list[Waypoint]:
        target = ctx.target or (ctx.station.pose if ctx.station else None)
        if target is None:
            raise PlanError(FailReason.ERROR, "no tray pose")
        pose = to_base(target, self.T_base_world)
        if pose is None:
            raise PlanError(
                FailReason.ERROR, f"cannot move {target.frame} to base"
            )
        dx, dy, dz = self.drop_offset
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        drop = np.array(
            [pose.x + c * dx - s * dy, pose.y + s * dx + c * dy, pose.z + dz]
        )
        lower_q = self._solve(
            "lower",
            drop + UP * (DROP_ABOVE_M - DROP_DESCEND_M),
            pose.yaw,
            self.joints.to_radians(joints),
            APPROACH_MAX_TILT_RAD,
            IK_SEEDS,
        )
        above_q = self._solve(
            "above",
            drop + UP * DROP_ABOVE_M,
            pose.yaw,
            lower_q,
            APPROACH_MAX_TILT_RAD,
        )
        above, lower = (self.joints.to_robot(q) for q in (above_q, lower_q))
        g = self.gripper
        closed = {GRIPPER: g.close}
        opened = {GRIPPER: g.open}
        clear = self._rise("clear", joints, drop[2] + DROP_ABOVE_M)
        if clear is not None:
            clear.targets.update(closed)
        return [
            *([clear] if clear is not None else []),
            Waypoint({**above, **closed}, "above"),
            Waypoint({**lower, **closed}, "lower"),
            Waypoint({**lower, **opened}, "release", GRIP_SETTLE_S),
            Waypoint({**above, **opened}, "retreat"),
        ]


class IkHoverSkill(_IkSkill):
    """A test from the HMI: the tip to ``HOVER_HEIGHT_M`` above the
    target, hold there, then the taught home pose. The gripper stays as it
    is. Once held, ``reach_error_m`` is the distance from the tip (FK of
    the measured joints) to the hover point: how well the arm reaches what
    IK asked for. It says nothing about the calibration; the tag gap
    does.
    """

    name = "ik_hover"
    strategy = Strategy.IK

    def __init__(
        self,
        arm: ArmCommander,
        kinematics: Kinematics,
        joints: ArmJoints,
        home: Mapping[str, float],
        T_base_world: np.ndarray | None = None,
        height_m: float = HOVER_HEIGHT_M,
        hold_s: float = HOVER_HOLD_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(arm, clock)
        self.kinematics = kinematics
        self.joints = joints
        self.home = dict(home)
        self.T_base_world = T_base_world
        self.height_m = height_m
        self.hold_s = hold_s
        self.point: np.ndarray | None = None
        self.reach_error_m: float | None = None
        self.tag_gap_m: float | None = None
        self.on_hold: Callable[[dict[str, float]], float | None] | None = None
        """Called with the measured joints at the end of the hold; gives
        the gripper tag's gap to FK in metres, None when not seen."""

    def plan(
        self, ctx: CycleContext, joints: dict[str, float]
    ) -> list[Waypoint]:
        self.reach_error_m = None
        self.tag_gap_m = None
        target = ctx.target or (ctx.station.pose if ctx.station else None)
        if target is None:
            raise PlanError(FailReason.ERROR, "no target pose")
        pose = to_base(target, self.T_base_world)
        if pose is None:
            raise PlanError(
                FailReason.ERROR, f"cannot move {target.frame} to base"
            )
        point = np.array([pose.x, pose.y, pose.z + self.height_m])
        self.point = point
        q = self._solve(
            "hover",
            point,
            pose.yaw,
            self.joints.to_radians(joints),
            APPROACH_MAX_TILT_RAD,
            IK_SEEDS,
        )
        hover = self.joints.to_robot(q)
        grip = {GRIPPER: joints[GRIPPER]}
        clear = self._rise("clear", joints, point[2])
        if clear is not None:
            clear.targets.update(grip)
        home = {**self.home, **grip}
        return [
            *([clear] if clear is not None else []),
            Waypoint({**hover, **grip}, "hover", self.hold_s, self._held),
            Waypoint(home, "home"),
        ]

    def _held(self, measured: dict[str, float]) -> SkillStatus | None:
        if self.point is not None:
            tip, _ = self._tip(measured)
            self.reach_error_m = float(np.linalg.norm(tip - self.point))
        if self.on_hold is not None:
            self.tag_gap_m = self.on_hold(dict(measured))
        return None


class TaughtPoseSkill(_WaypointSkill):
    """Go to a taught joint pose (home, inspect).

    ``gripper`` overrides the taught gripper value, for example to keep a
    held block closed in the jaws.
    """

    strategy = Strategy.TAUGHT

    def __init__(
        self,
        name: str,
        joints: Mapping[str, float],
        arm: ArmCommander,
        gripper: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(arm, clock)
        self.name = f"taught_{name}"
        self.pose = dict(joints)
        if gripper is not None:
            self.pose[GRIPPER] = gripper

    def plan(
        self, ctx: CycleContext, joints: dict[str, float]
    ) -> list[Waypoint]:
        return [Waypoint(dict(self.pose), self.name)]
