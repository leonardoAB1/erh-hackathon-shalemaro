"""Tests the operator starts from the HMI's Tests panel.

- Hover: IK to a few centimetres above a station, hold, then home. Reports
  the reach error and the gripper tag's gap to FK.
- Calibration check: no motion. The gripper tag seen by the overhead
  camera against FK of the measured joints and the calibration.
- Pick, place or home once, through the same skills as a cycle.
- Recalibrate: the hand-eye fit from the newest recording, in the
  background. The result is a candidate the operator installs or not.

Motion runs through the orchestrator's supervisor, so Stop, Emergency stop
and Take over work as in a cycle. The station provides a ``TestBench``;
the orchestrator offers no tests without one.
"""

import math
import shutil
import threading
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import numpy as np

from shalemaro.contracts import (
    CalibrationView,
    EpisodeView,
    RecalView,
    StationRole,
)
from shalemaro.fsm import Step
from shalemaro.skills import Skill

HOVER = "hover"
CALIB_CHECK = "calib_check"
PICK = "pick"
PLACE_GOOD = "place_good"
PLACE_BAD = "place_bad"
HOME = "home"

MOTION_TESTS: dict[str, Step] = {
    HOVER: Step.PICK,
    PICK: Step.PICK,
    PLACE_GOOD: Step.PLACE,
    PLACE_BAD: Step.PLACE,
    HOME: Step.HOME,
}
"""Tests that move the arm, and the step they show as."""
PLACE_ROLES: dict[str, StationRole] = {
    PLACE_GOOD: StationRole.GOOD_TRAY,
    PLACE_BAD: StationRole.BAD_TRAY,
}
HOVER_ROLES = frozenset(
    {StationRole.PICK_AREA, StationRole.GOOD_TRAY, StationRole.BAD_TRAY}
)
"""Stations the hover test may go above."""

GAP_OK_M = 0.02
"""A calibration check passes when the gripper tag is this close to where
FK and the calibration put it."""
M_TO_MM = 1e3
IDLE = "idle"
RUNNING = "running"
DONE = "done"
FAILED = "failed"
BACKUP_STAMP = "%Y%m%dT%H%M%SZ"


class TestError(Exception):
    """A test cannot run; the message says why, for the operator."""

    __test__ = False  # not a pytest class


class TestBench(Protocol):
    """What the station gives the Tests panel."""

    def calibration(self) -> CalibrationView: ...

    def tag_gap_m(self, joints: dict[str, float] | None = None) -> float:
        """One look at the gripper tag against FK of ``joints`` (the
        measured joints when None). Raises ``TestError`` when it cannot
        be checked."""

    def hover_skill(self) -> Skill:
        """A fresh hover skill. Raises ``TestError`` when unavailable."""

    def recalibration(self) -> RecalView: ...

    def recalibrate(self) -> None:
        """Start the fit in the background. Raises ``TestError``."""

    def install(self) -> str:
        """Install the candidate; returns what was done. Raises
        ``TestError``."""


def tag_gap(
    T_world_base: np.ndarray,
    T_base_tag: np.ndarray,
    T_world_tag: np.ndarray,
) -> float:
    """Metres between the tag where FK and the calibration put it and
    where the camera sees it."""
    expected = T_world_base @ T_base_tag
    return float(np.linalg.norm(expected[:3, 3] - T_world_tag[:3, 3]))


def base_change(old: np.ndarray, new: np.ndarray) -> tuple[float, float]:
    """How far and how much a new ``T_world_base`` moves and turns the
    base against the old one: metres and degrees."""
    shift = float(np.linalg.norm(new[:3, 3] - old[:3, 3]))
    turn = new[:3, :3] @ old[:3, :3].T
    cos = (np.trace(turn) - 1.0) / 2.0
    return shift, math.degrees(math.acos(float(np.clip(cos, -1.0, 1.0))))


def calibration_view(calibration) -> CalibrationView:  # noqa: ANN001
    """The panel's line for a ``handeye.Calibration`` (or None)."""
    if calibration is None or calibration.T_world_base is None:
        return CalibrationView()
    rms = calibration.rms_m
    return CalibrationView(
        present=True,
        source=calibration.world_source,
        created_unix=calibration.created_unix,
        fit_median_px=calibration.fit_median_px,
        rms_mm=None if rms is None else rms * M_TO_MM,
    )


def install_calibration(candidate, path: Path | None = None) -> Path:  # noqa: ANN001
    """Save ``candidate`` as the calibration, keeping the file it replaces
    as ``calibration.<utc>.json`` next to it. Camera poses the candidate
    does not have are kept from the old file. Returns the saved path."""
    from shalemaro.perception import handeye

    path = path or handeye.calibration_path()
    current = handeye.load(path)
    if current is not None:
        cameras = {**current.T_world_cam, **candidate.T_world_cam}
        candidate = replace(candidate, T_world_cam=cameras)
    if path.exists():
        stamp = datetime.now(UTC).strftime(BACKUP_STAMP)
        shutil.copy2(path, path.with_name(f"{path.stem}.{stamp}{path.suffix}"))
    return handeye.save(candidate, path)


@dataclass
class Candidate:
    """A finished fit: the calibration to install and what the panel
    shows about it."""

    calibration: object
    view: RecalView


Work = Callable[[Callable[[str], None]], Candidate]
"""The fit: takes a progress callback (one line for the operator) and
returns the candidate, or raises with a message."""


@dataclass
class RecalJob:
    """Runs one fit at a time in a background thread."""

    work: Work
    _view: RecalView = field(default_factory=RecalView)
    _candidate: Candidate | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _thread: threading.Thread | None = None

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def candidate(self) -> Candidate | None:
        return self._candidate

    def view(self) -> RecalView:
        with self._lock:
            return replace(self._view, episodes=list(self._view.episodes))

    def start(self) -> None:
        if self.busy:
            raise TestError("A recalibration is already running")
        with self._lock:
            self._candidate = None
            self._view = RecalView(stage=RUNNING, detail="starting")
        self._thread = threading.Thread(
            target=self._run, name="recalibrate", daemon=True
        )
        self._thread.start()

    def wait(self, timeout: float | None = None) -> None:
        """Block until the fit ends (for tests and tools only)."""
        if self._thread is not None:
            self._thread.join(timeout)

    def installed(self) -> None:
        """The candidate went in: nothing left to install."""
        with self._lock:
            self._view.installable = False
            self._candidate = None

    def _progress(self, detail: str) -> None:
        with self._lock:
            self._view.detail = detail

    def _run(self) -> None:
        try:
            candidate = self.work(self._progress)
        except Exception as error:  # noqa: BLE001 - shown on the panel
            with self._lock:
                self._view = RecalView(stage=FAILED, detail=str(error))
            return
        view = replace(candidate.view, stage=DONE, installable=True)
        with self._lock:
            self._candidate = Candidate(candidate.calibration, view)
            self._view = view


def episode_views(checks) -> list[EpisodeView]:  # noqa: ANN001
    """``handeye_tag.EpisodeCheck`` rows for the panel."""
    return [
        EpisodeView(
            c.episode,
            c.frames,
            c.held_out_median_px,
            c.base_shift_m * M_TO_MM,
        )
        for c in checks
    ]
