"""A simulated arm for tests and the HMI's fake mode.

Each ``read_joints`` is one tick: every joint moves towards its target by
at most ``rate`` robot units. Closing the gripper on a block stops the
jaws at ``held``; a missed grasp closes them to ``empty_close``.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field

from shalemaro.policy.arm import JOINTS

GRIPPER = "gripper.pos"
DEFAULT_RATE = 5.0
"""Robot units per tick."""
DEFAULT_HELD = 15.0
"""Gripper value with a block in the jaws."""
DEFAULT_EMPTY_CLOSE = 0.5
"""Gripper value when it closes on nothing."""


@dataclass
class FakeArm:
    joints: dict[str, float] = field(
        default_factory=lambda: {j: 0.0 for j in JOINTS}
    )
    rate: float = DEFAULT_RATE
    held: float = DEFAULT_HELD
    empty_close: float = DEFAULT_EMPTY_CLOSE
    misses: int = 0
    """The next ``misses`` grasps close on nothing."""
    block_present: bool = True
    """False: every grasp misses."""
    torque: bool = True
    holds: int = 0
    sent: int = 0
    targets: dict[str, float] = field(default_factory=dict)
    holding: bool = False
    joint_names: tuple[str, ...] = JOINTS
    frozen: bool = False
    """Simulate a jammed arm: it reads but never moves."""

    def __post_init__(self) -> None:
        self.targets = dict(self.joints)
        self._closed = self.holding
        """One grasp decision per close of the jaws."""

    def read_joints(self) -> dict[str, float] | None:
        self.tick()
        return dict(self.joints)

    def send_targets(self, targets: Mapping[str, float]) -> None:
        self.sent += 1
        closing = (
            GRIPPER in targets
            and targets[GRIPPER] < self.held
            and targets[GRIPPER] < self.targets.get(GRIPPER, 0.0)
        )
        opening = GRIPPER in targets and targets[GRIPPER] > self.held
        if closing and not self._closed:
            self._closed = True
            self.holding = self._grasps()
        if opening:
            self._closed = False
            self.holding = False
        self.targets.update(targets)

    def _grasps(self) -> bool:
        """Whether the closing jaws catch a block."""
        if self.joints[GRIPPER] < self.held:
            return False
        if not self.block_present:
            return False
        if self.misses > 0:
            self.misses -= 1
            return False
        return True

    def hold(self) -> None:
        self.holds += 1
        self.targets = dict(self.joints)

    def release_torque(self) -> None:
        self.torque = False

    def tick(self) -> None:
        if not self.torque or self.frozen:
            return
        for name, target in self.targets.items():
            if name == GRIPPER:
                floor = self.held if self.holding else self.empty_close
                target = max(target, floor)
            current = self.joints[name]
            step = max(-self.rate, min(self.rate, target - current))
            self.joints[name] = current + step
