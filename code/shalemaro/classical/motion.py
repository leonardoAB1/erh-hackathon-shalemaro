"""Joint-space motion for the SO-101: minimum-jerk moves, gripper, stop.

The arm is driven through Physical AI Studio's SO-101 driver in
``degrees`` mode, with the follower calibration read from Studio's
database, so Studio's camera feed can stay open while this runs.
"""

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np

CONTROL_HZ = 30.0
MAX_JOINT_SPEED_DPS = 60.0
MIN_MOVE_S = 0.6
SETTLE_S = 0.3
GRIPPER = 5
DEFAULT_DB = Path.home() / "shalemaro-data/studio/data/physicalai.db"
FOLLOWER_NAME = "SO101 Follower"


def min_jerk(q0: np.ndarray, q1: np.ndarray, steps: int) -> np.ndarray:
    """``steps`` waypoints from ``q0`` (exclusive) to ``q1`` (inclusive)."""
    s = np.linspace(0.0, 1.0, steps + 1)[1:]
    blend = 10 * s**3 - 15 * s**4 + 6 * s**5
    return q0 + np.outer(blend, q1 - q0)


def move_duration(
    q0: np.ndarray, q1: np.ndarray, speed_dps: float = MAX_JOINT_SPEED_DPS
) -> float:
    """Seconds for a move whose fastest joint averages ``speed_dps``.

    The gripper (percent) is left out of the speed limit.
    """
    delta = np.abs(np.asarray(q1) - np.asarray(q0))[:GRIPPER]
    return max(MIN_MOVE_S, float(delta.max()) / speed_dps)


def follower_config(
    db: Path = DEFAULT_DB, name: str = FOLLOWER_NAME
) -> dict[str, Any]:
    """Port and calibration of the follower arm from Studio's database.

    Raises:
        LookupError: If no robot with that name is stored.
    """
    uri = f"file:{db}?mode=ro"
    with sqlite3.connect(uri, uri=True) as con:
        row = con.execute(
            "select payload from project_robots where name = ?", (name,)
        ).fetchone()
    if row is None:
        msg = f"no robot named {name!r} in {db}"
        raise LookupError(msg)
    payload = json.loads(row[0])
    return {
        "port": payload["connection_string"],
        "calibration": payload["calibration"],
    }


class Arm:
    """Follower arm in degrees, with smooth moves and a safe stop."""

    def __init__(self, port: str, calibration: dict, dry_run: bool) -> None:
        self.dry_run = dry_run
        self._robot = None
        self._last = np.zeros(GRIPPER + 1)
        if not dry_run:
            from physicalai_so101_plugin import SO101

            self._robot = SO101(
                port=port, calibration=calibration, unit="degrees"
            )

    def connect(self) -> None:
        if self._robot is not None:
            self._robot.connect()
            self._last = self.state()

    def state(self) -> np.ndarray:
        if self._robot is None:
            return self._last.copy()
        obs = self._robot.get_observation()
        return np.asarray(obs.joint_positions, float)

    def set_torque(self, enabled: bool) -> None:
        if self._robot is not None:
            self._robot.set_torque(enabled=enabled)

    def move_to(
        self, target: np.ndarray, speed_dps: float = MAX_JOINT_SPEED_DPS
    ) -> None:
        """Minimum-jerk move to ``target`` at ``CONTROL_HZ``."""
        start = self.state() if self._robot is not None else self._last
        target = np.asarray(target, float)
        steps = max(
            1, int(move_duration(start, target, speed_dps) * CONTROL_HZ)
        )
        if self._robot is None:
            print(f"  [dry] move -> {np.round(target, 1).tolist()}")
            self._last = target
            return
        period = 1.0 / CONTROL_HZ
        for q in min_jerk(start, target, steps):
            tick = time.monotonic()
            self._robot.send_action(q.astype(np.float32))
            time.sleep(max(0.0, period - (time.monotonic() - tick)))
        self._last = target
        time.sleep(SETTLE_S)

    def gripper(self, percent: float) -> None:
        target = self._last.copy()
        target[GRIPPER] = percent
        self.move_to(target)

    def stop(self) -> None:
        """Hold where the arm is now, then release torque (Ctrl+C path).

        The arm drops once torque is off, so keep a hand under it.
        """
        if self._robot is None:
            return
        try:
            self._robot.send_action(self.state().astype(np.float32))
            time.sleep(SETTLE_S)
        finally:
            self._robot.set_torque(enabled=False)
            self._robot.torque_on_disconnect = False
            self._robot.disconnect()

    def close(self) -> None:
        if self._robot is not None:
            self._robot.disconnect()  # idempotent; follower keeps torque
