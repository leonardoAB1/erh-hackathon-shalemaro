"""The calibration file is reloaded when someone else writes it."""

import os

import numpy as np
import pytest

from shalemaro.orchestrator import HOUSEKEEPING_PERIOD_S
from shalemaro.perception import handeye
from tests.test_orchestrator import make_rig

NS_PER_S = 1_000_000_000


def outside_write(path, calibration: handeye.Calibration) -> None:  # noqa: ANN001
    """Another tool writes the file, a moment later."""
    stamp = path.stat().st_mtime_ns if path.exists() else 0
    handeye.save(calibration, path)
    later = stamp + NS_PER_S
    os.utime(path, ns=(later, later))


def test_missing_file_is_not_a_change(tmp_path) -> None:  # noqa: ANN001
    watched = handeye.CalibrationFile(tmp_path / "calibration.json")
    assert not watched.changed()
    assert watched.load() is None


def test_a_file_that_appears_is_a_change(tmp_path) -> None:  # noqa: ANN001
    path = tmp_path / "calibration.json"
    watched = handeye.CalibrationFile(path)
    watched.load()
    outside_write(path, handeye.Calibration(T_world_base=np.eye(4)))
    assert watched.changed()
    assert watched.load().T_world_base is not None
    assert not watched.changed()


def test_own_saves_are_not_a_change(tmp_path) -> None:  # noqa: ANN001
    watched = handeye.CalibrationFile(tmp_path / "calibration.json")
    watched.save(handeye.Calibration(world_source="gripper_tag"))
    assert not watched.changed()


def test_an_outside_write_is_a_change(tmp_path) -> None:  # noqa: ANN001
    path = tmp_path / "calibration.json"
    watched = handeye.CalibrationFile(path)
    watched.save(handeye.Calibration(world_source="tape_corners"))
    outside_write(path, handeye.Calibration(world_source="gripper_tag"))
    assert watched.changed()
    assert watched.load().world_source == "gripper_tag"


def test_a_half_written_file_is_read_again_later(tmp_path) -> None:  # noqa: ANN001
    path = tmp_path / "calibration.json"
    watched = handeye.CalibrationFile(path)
    path.write_text('{"T_world_base": [[1, 0', newline="\n")
    assert watched.changed()
    with pytest.raises(ValueError, match="unreadable"):
        watched.load()
    assert not watched.changed()  # not reported again every second
    outside_write(path, handeye.Calibration(world_source="gripper_tag"))
    assert watched.load().world_source == "gripper_tag"


def test_housekeeping_runs_while_idle_once_per_period() -> None:
    rig = make_rig()
    calls: list[float] = []

    def keep() -> str | None:
        calls.append(rig.orch.clock())
        return "Calibration reloaded: gripper_tag" if len(calls) == 1 else None

    rig.orch.housekeeping = keep
    for _ in range(int(3 * HOUSEKEEPING_PERIOD_S / 0.05)):
        rig.orch.tick()
    assert 2 <= len(calls) <= 4
    assert all(
        b - a >= HOUSEKEEPING_PERIOD_S
        for a, b in zip(calls, calls[1:], strict=False)
    )
    texts = [e.text for e in rig.orch.events]
    assert "Calibration reloaded: gripper_tag" in texts


def test_housekeeping_waits_while_the_arm_moves() -> None:
    rig = make_rig()
    rig.pick.ticks = 1000
    calls: list[int] = []
    rig.orch.housekeeping = lambda: calls.append(1)
    rig.orch.command("step")
    rig.run(until=lambda o: o.supervisor.busy)
    before = len(calls)
    for _ in range(int(3 * HOUSEKEEPING_PERIOD_S / 0.05)):
        rig.orch.tick()
    assert rig.orch.supervisor.busy
    assert len(calls) == before


def test_housekeeping_errors_do_not_fault_the_run() -> None:
    rig = make_rig()

    def broken() -> str | None:
        raise ValueError("calibration.json unreadable")

    rig.orch.housekeeping = broken
    rig.orch.tick()
    assert rig.orch.run_state.value == "idle"
    assert any("unreadable" in e.text for e in rig.orch.events)
