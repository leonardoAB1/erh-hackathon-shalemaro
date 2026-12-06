"""The real station's ``TestBench``: what the HMI's Tests panel runs.

The gripper tag check, the hover skill and the recalibration from the
newest Studio recording all read the calibration the cell uses now, and
an installed calibration replaces it without restarting the HMI.
"""

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from shalemaro.cell_tests import (
    Candidate,
    RecalJob,
    TestError,
    base_change,
    calibration_view,
    episode_views,
    install_calibration,
    tag_gap,
)
from shalemaro.contracts import CalibrationView, RecalView

GRIPPER_JOINT = "gripper.pos"
DATASETS = Path("studio") / "datasets"
"""Studio's recordings, under the data folder."""
DATASET_MARKER = Path("meta") / "info.json"
RECAL_DIR = Path("calib") / "recal"
ROWS_FILE = "rows.csv"
CHECK_EPISODES = 6
"""Leave-one-out refits on the last episodes only: each takes seconds."""
M_TO_MM = 1e3


def data_dir() -> Path:
    from shalemaro.bench.paths import DATA_DIR_ENV, REPO_ROOT

    return Path(os.environ.get(DATA_DIR_ENV, REPO_ROOT / "data"))


def newest_dataset(root: Path) -> Path:
    """The most recently written LeRobot dataset under ``root``."""
    found = sorted(
        root.glob(f"*/{DATASET_MARKER}"), key=lambda p: p.stat().st_mtime
    )
    if not found:
        raise TestError(f"No recording in {root}")
    return found[-1].parents[1]


class StationBench:
    """Tests on the real cell. ``rebuild`` swaps the skills and monitors
    that depend on the calibration after an install."""

    def __init__(
        self,
        cell: Any,
        arm: Any,
        joints: Any,
        home: dict[str, float] | None,
        rebuild: Callable[[Any], None],
    ) -> None:
        self.cell = cell
        self.arm = arm
        self.joints = joints
        self.home = home
        self.rebuild = rebuild
        self.job = RecalJob(self._fit)

    # --- calibration check ------------------------------------------

    def calibration(self) -> CalibrationView:
        return calibration_view(self.cell.calibration)

    def _tag_parts(self) -> tuple[Any, np.ndarray, int]:
        from shalemaro.perception.survey import gripper_tag_id

        calibration = self.cell.calibration
        if calibration is None or calibration.T_world_base is None:
            raise TestError("No hand-eye calibration: recalibrate first")
        if calibration.T_link_tag is None or not calibration.tag_link:
            raise TestError("The calibration has no gripper tag pose")
        camera = calibration.T_world_cam.get("overhead")
        if camera is None:
            raise TestError("No overhead camera pose: run a survey first")
        tag = gripper_tag_id(self.cell.config)
        if tag is None:
            raise TestError("station.toml: set [calibration] gripper_tag")
        return calibration, camera, tag

    def tag_gap_m(self, joints: dict[str, float] | None = None) -> float:
        from shalemaro.perception.tags import detect_tags
        from shalemaro.policy.kinematics import BASE_LINK, Kinematics

        calibration, T_world_cam, tag = self._tag_parts()
        frame = self.cell.overhead.latest()
        if frame is None:
            raise TestError("No overhead frame from Studio")
        found = {
            t.id: t.T_cam_tag
            for t in detect_tags(
                frame,
                self.cell.intrinsics,
                size_m=self.cell.config.tag_size_m,
            )
        }
        if tag not in found:
            raise TestError(
                f"Gripper tag {tag} not seen: turn it to the overhead camera"
            )
        reading = joints or self.arm.read_joints()
        if not reading:
            raise TestError("No joint reading from Studio")
        kinematics = Kinematics(base=BASE_LINK, tip=calibration.tag_link)
        q = self.joints.to_radians(reading)
        if len(kinematics.active) > len(q):
            gripper = self.joints.maps["gripper"].to_rad(reading[GRIPPER_JOINT])
            q = np.r_[q, gripper]
        T_base_tag = kinematics.fk(q) @ calibration.T_link_tag
        return tag_gap(
            calibration.T_world_base, T_base_tag, T_world_cam @ found[tag]
        )

    # --- hover --------------------------------------------------------

    def hover_skill(self) -> Any:
        from shalemaro.perception.frames import invert
        from shalemaro.policy.ik_skill import IkHoverSkill
        from shalemaro.policy.kinematics import Kinematics

        calibration = self.cell.calibration
        if calibration is None or calibration.T_world_base is None:
            raise TestError("No hand-eye calibration: recalibrate first")
        if self.home is None:
            raise TestError("Home pose not taught")
        skill = IkHoverSkill(
            self.arm,
            Kinematics(),
            self.joints,
            self.home,
            invert(calibration.T_world_base),
        )

        def gap(measured: dict[str, float]) -> float | None:
            try:
                return self.tag_gap_m(measured)
            except TestError:
                return None

        skill.on_hold = gap
        return skill

    # --- recalibration ----------------------------------------------

    def recalibration(self) -> RecalView:
        return self.job.view()

    def recalibrate(self) -> None:
        self.job.start()

    def _fit(self, progress: Callable[[str], None]) -> Candidate:
        from shalemaro.perception import handeye_tag

        calibration = self.cell.calibration
        camera = (
            calibration.T_world_cam.get("overhead") if calibration else None
        )
        if camera is None:
            raise TestError("No overhead camera pose: run a survey first")
        dataset = newest_dataset(data_dir() / DATASETS)
        out = data_dir() / RECAL_DIR
        out.mkdir(parents=True, exist_ok=True)
        rows = out / ROWS_FILE
        progress(f"Finding tags in {dataset.name}")
        count = handeye_tag.extract(dataset, rows)
        progress(f"{count} tag sightings: fitting")
        try:
            fitted = handeye_tag.fit_rows(
                rows, self.cell.config, max_episodes=CHECK_EPISODES
            )
        except ValueError as error:
            raise TestError(str(error)) from error
        candidate = handeye_tag.calibration_from_fit(fitted, camera)
        shift = turn = None
        if calibration is not None and calibration.T_world_base is not None:
            moved, turn = base_change(
                calibration.T_world_base, candidate.T_world_base
            )
            shift = moved * M_TO_MM
        view = RecalView(
            dataset=dataset.name,
            frames=fitted.fit.frames,
            median_px=fitted.fit.median_px,
            p90_px=fitted.fit.p90_px,
            episodes=episode_views(fitted.checks),
            base_shift_mm=shift,
            base_turn_deg=turn,
            detail=f"{fitted.episodes} episodes",
        )
        return Candidate(candidate, view)

    def install(self) -> str:
        candidate = self.job.candidate
        if candidate is None:
            raise TestError("Nothing to install: recalibrate first")
        calibration_file = self.cell.calibration_file
        path = install_calibration(candidate.calibration, calibration_file.path)
        self.cell.calibration = calibration_file.load()
        self.rebuild(self.cell.calibration)
        self.job.installed()
        return f"Calibration installed in {path}, the old one kept"
