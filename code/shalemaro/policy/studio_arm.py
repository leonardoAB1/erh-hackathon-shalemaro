"""``ArmCommander`` over a Studio session, for the classical skills.

Joint targets go through the ``targets`` control that
scripts/patch_studio_targets.py adds to Studio: the first ``send_targets``
switches the session to it, later ones only move the targets. The control
moves the follower towards them by at most ``max_step`` per tick, so a far
target is reached at a bounded speed rather than in a jump.
"""

from dataclasses import dataclass, field

from shalemaro.policy.arm import JOINTS
from shalemaro.policy.studio import (
    TARGETS_HZ,
    TARGETS_MAX_STEP,
    Pending,
    StudioSession,
    targets_control,
)

TARGETS = "targets"


@dataclass
class StudioArm:
    session: StudioSession
    hz: float = TARGETS_HZ
    max_step: float = TARGETS_MAX_STEP
    joint_names: tuple[str, ...] = JOINTS
    last: Pending | None = None
    """The last command sent, to check its ack."""
    _switching: Pending | None = field(default=None, repr=False)
    _stopped: bool = field(default=False, repr=False)
    """Held or released by us, before Studio's state says so."""

    def read_joints(self) -> dict[str, float] | None:
        return self.session.joints()

    def targets_active(self) -> bool:
        """Whether the targets control runs, or is being switched to."""
        if self._stopped:
            return False
        control = self.session.control()
        if control is not None and control.get("type") == TARGETS:
            return True
        switching = self._switching
        return switching is not None and not switching.done

    def send_targets(self, targets: dict[str, float]) -> None:
        """Move towards ``targets``; joints left out keep their target.

        Raises:
            ValueError: A joint name the arm does not have.
            ConnectionError: The session is not connected.
        """
        unknown = sorted(set(targets) - set(self.joint_names))
        if unknown:
            raise ValueError(f"Unknown joints {unknown}")
        if not self.targets_active():
            control = targets_control(self.hz, self.max_step)
            self._switching = self.session.set_control(control)
            self._stopped = False
        values = {name: float(value) for name, value in targets.items()}
        self.last = self.session.set_targets(values)

    def hold(self) -> None:
        self._switching, self._stopped = None, True
        self.last = self.session.hold()

    def release_torque(self) -> None:
        self._switching, self._stopped = None, True
        self.last = self.session.release_torque()
