"""How classical skills command the arm, whoever owns the serial bus.

Joint values are in the robot's own units, keyed by the names the datasets
use (``shoulder_pan.pos``, ..., ``gripper.pos``). The Studio bridge
implements this over Studio's runtime session; tests use a fake.
"""

from typing import Protocol

JOINTS = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
)


class ArmCommander(Protocol):
    joint_names: tuple[str, ...]

    def read_joints(self) -> dict[str, float] | None:
        """Latest measured joint positions, None if none arrived yet."""

    def send_targets(self, targets: dict[str, float]) -> None:
        """Joint position targets; the arm moves towards them."""

    def hold(self) -> None:
        """Stop where it is, torque on."""

    def release_torque(self) -> None:
        """Emergency stop: torque off."""
