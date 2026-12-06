"""Robot joint units to URDF radians and back.

What the SO-101 reports, as Studio runs it on the station (checked in the
``physicalai_so101_plugin`` 0.3.0 driver and the ``pick-demos`` dataset
stats, whose body joints span exactly -100..100):

- Studio's robot setting ``unit`` is ``normalized`` (the default). Each
  body joint maps its calibrated tick range ``[range_min, range_max]``
  linearly onto -100..100. The gripper maps it onto 0..100, 0 closed.
- With ``unit = "degrees"`` body joints are degrees from the middle of
  the calibrated range; the gripper stays 0..100.

The URDF (new calibration) has zero at the LeRobot homing pose, which the
calibration puts at tick ``HOMING_TICK``. So per joint, with ticks of
``TICK_RAD`` radians::

    radians = sign * (tick - HOMING_TICK) * TICK_RAD + trim_rad

which is linear in the robot value: ``radians = scale * value + offset``.
``range_min`` and ``range_max`` come from Studio's calibration of the
follower; ``sign`` and ``trim_rad`` are checked on the station.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from shalemaro.policy.arm import JOINTS
from shalemaro.policy.kinematics import ARM_JOINTS

TICKS_PER_TURN = 4096
TICK_RAD = 2 * math.pi / TICKS_PER_TURN
HOMING_TICK = 2047
"""Tick of the homing pose: LeRobot's calibration sets the middle pose to
half a turn."""
NORMALIZED = "normalized"
DEGREES = "degrees"
BODY_SPAN = 200.0
"""Normalized body joints run from -100 to 100."""
GRIPPER_SPAN = 100.0
"""The gripper runs from 0 (closed) to 100 (open)."""
GRIPPER = "gripper"
SUFFIX = ".pos"


@dataclass(frozen=True)
class JointMap:
    """``radians = scale * value + offset``, one joint."""

    scale: float
    """Radians per robot unit, sign included."""
    offset: float
    """Radians at robot value 0."""

    def to_rad(self, value: float) -> float:
        return self.scale * value + self.offset

    def to_robot(self, radians: float) -> float:
        return (radians - self.offset) / self.scale

    @classmethod
    def from_calibration(
        cls,
        range_min: float,
        range_max: float,
        sign: float = 1.0,
        trim_rad: float = 0.0,
        gripper: bool = False,
        unit: str = NORMALIZED,
    ) -> "JointMap":
        span = range_max - range_min
        if span <= 0:
            raise ValueError("range_max must be above range_min")
        if gripper or unit == NORMALIZED:
            full = GRIPPER_SPAN if gripper else BODY_SPAN
            # value 0 sits at range_min (gripper) or mid-range (body).
            zero_tick = range_min if gripper else range_min + span / 2
            ticks_per_unit = span / full
        elif unit == DEGREES:
            zero_tick = range_min + span / 2
            ticks_per_unit = 1 / math.degrees(TICK_RAD)
        else:
            raise ValueError(f"unknown joint unit {unit!r}")
        return cls(
            scale=sign * ticks_per_unit * TICK_RAD,
            offset=sign * (zero_tick - HOMING_TICK) * TICK_RAD + trim_rad,
        )


class ArmJoints:
    """All joints of the arm: robot dicts to IK vectors and back."""

    def __init__(self, maps: Mapping[str, JointMap]) -> None:
        missing = [j for j in ARM_JOINTS if j not in maps]
        if missing:
            raise ValueError(f"no unit mapping for {missing}")
        self.maps = dict(maps)

    def to_radians(self, robot: Mapping[str, float]) -> np.ndarray:
        """Arm joints (no gripper) in ``ARM_JOINTS`` order."""
        return np.array(
            [self.maps[j].to_rad(robot[j + SUFFIX]) for j in ARM_JOINTS]
        )

    def to_robot(self, q: np.ndarray) -> dict[str, float]:
        """Arm joint targets in robot units, keyed ``<joint>.pos``."""
        return {
            j + SUFFIX: float(self.maps[j].to_robot(float(angle)))
            for j, angle in zip(ARM_JOINTS, q, strict=True)
        }

    @classmethod
    def from_config(cls, data: Mapping) -> "ArmJoints":
        """From the ``[arm]`` section of ``station.toml``."""
        unit = data.get("unit", NORMALIZED)
        maps = {}
        for name, cal in data.get("joints", {}).items():
            maps[name] = JointMap.from_calibration(
                range_min=cal["range_min"],
                range_max=cal["range_max"],
                sign=cal.get("sign", 1.0),
                trim_rad=cal.get("trim_rad", 0.0),
                gripper=name == GRIPPER,
                unit=unit,
            )
        return cls(maps)


@dataclass(frozen=True)
class GripperSettings:
    """Gripper commands in robot units (0 closed, 100 open)."""

    open: float = 40.0
    close: float = 0.0
    """Commanded to grasp; the block stops the jaws before it."""
    empty: float = 3.0
    """Closed past this means nothing is in the jaws."""
    held_max: float = 30.0
    """A reading between ``empty`` and this means a block is in the jaws,
    for a takeover; wider is open."""

    def holds(self, value: float) -> bool:
        """Whether a gripper reading looks like a block in the jaws."""
        return self.empty < value < self.held_max

    @classmethod
    def from_config(cls, data: Mapping) -> "GripperSettings":
        section = data.get(GRIPPER, {})
        default = cls()
        return cls(
            open=section.get("open", default.open),
            close=section.get("close", default.close),
            empty=section.get("empty", default.empty),
            held_max=section.get("held_max", default.held_max),
        )


def load_pose(data: Mapping, name: str) -> dict[str, float]:
    """A taught joint pose from ``[poses.<name>]``, keyed ``<joint>.pos``.

    Refuses a pose still marked ``placeholder = true``: it was never
    taught on this arm, so moving to it is not safe.
    """
    section = data.get("poses", {}).get(name)
    if section is None:
        raise KeyError(f"no taught pose [poses.{name}] in station.toml")
    if section.get("placeholder", False):
        raise ValueError(
            f"pose {name!r} is a placeholder: teach it with "
            "python -m shalemaro.policy.teach"
        )
    return {
        j: float(section[j.removesuffix(SUFFIX)])
        for j in JOINTS
        if j.removesuffix(SUFFIX) in section
    }


def resolve_pose(
    data: Mapping, name: str, fallback: str = ""
) -> tuple[dict[str, float] | None, str, str]:
    """The pose ``name``, or ``fallback`` while ``name`` is not taught
    (missing or a placeholder).

    Returns the joints (None when neither can be used), the name of the
    pose used and why ``name`` itself was not.
    """
    try:
        return load_pose(data, name), name, ""
    except (KeyError, ValueError) as error:
        why = str(error)
    if fallback and fallback != name:
        try:
            return load_pose(data, fallback), fallback, why
        except (KeyError, ValueError) as error:
            why = f"{why}; {error}"
    return None, "", why
