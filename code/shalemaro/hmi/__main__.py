"""Run the operator HMI.

    pixi run hmi --fake                  # laptop, no hardware
    pixi run hmi --fake --videos DIR     # same, with recorded clips
    scripts/hmi.sh                       # station, with Studio's Python
    scripts/hmi.sh --truth bad           # station, every block is bad

Without ``--fake`` the cameras are Studio's shared-memory streams and the
cell comes from ``build_station``. In fake mode the cameras loop
``<videos>/<camera>.mp4`` where it exists (default ``data/videos``).
Ctrl+C sends an emergency stop.

Each cycle is logged to ``cycles.csv``. When the truth is known, a trial
row also goes to ``trials.csv`` for the success rate: ``--truth`` for a
batch of one kind, or ``truth.txt`` in the monitor folder (``good`` or
``bad``), read every cycle, to switch between batches without a restart.
"""

import argparse
import tempfile
from collections.abc import Callable
from pathlib import Path

from shalemaro.bench.paths import monitor_dir
from shalemaro.bench.trials import BAD, GOOD, Trial, log_trial
from shalemaro.config import DEFAULT_CONFIG, CellConfig, load
from shalemaro.contracts import StationRole
from shalemaro.orchestrator import (
    CycleRecord,
    Orchestrator,
    Timing,
    log_cycle,
    log_timing,
)
from shalemaro.perception.cameras import (
    OVERHEAD,
    CameraSource,
    add_overlay,
    fake_cameras,
    studio_cameras,
    studio_services,
)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
DEFAULT_VIDEOS = DEFAULT_CONFIG.parents[1] / "data" / "videos"
"""Recorded clips for fake mode, in the gitignored data folder."""
CAMERAS_SECTION = "cameras"
"""Optional ``[cameras]`` table in station.toml: a string value is a
Studio service name, a table (``[cameras.overhead]``) holds the serial and
intrinsics. See ``perception.cameras.studio_services``."""


TRUTH_FILE = "truth.txt"
"""In the monitor folder: ``good`` or ``bad``, the kind of block now in
the pick area. Overrides ``--truth``; anything else means unknown."""
LAYOUT = "station"
"""``Trial.layout`` of the HMI's trials."""
BOWLS: dict[StationRole, str] = {
    StationRole.GOOD_TRAY: GOOD,
    StationRole.BAD_TRAY: BAD,
    StationRole.DEFECT_TRAY: BAD,
}
"""Which bowl a block ends up in, from the role of its target station."""


class StationNotWired(RuntimeError):
    pass


def build_station(
    config: CellConfig,
    cameras: dict[str, CameraSource],
    on_cycle: Callable[[CycleRecord], None],
    on_timing: Timing,
) -> Orchestrator:
    """The real cell and skills, from ``shalemaro.station``."""
    from shalemaro.station import StationError
    from shalemaro.station import build_station as build

    try:
        return build(config, cameras, on_cycle, on_timing)
    except StationError as error:
        raise StationNotWired(str(error)) from error


def read_truth(folder: Path, default: str | None) -> str | None:
    """``good`` or ``bad`` from ``truth.txt`` in ``folder``, else
    ``default``."""
    path = folder / TRUTH_FILE
    if not path.is_file():
        return default
    text = path.read_text().strip().lower()
    return text if text in (GOOD, BAD) else None


def trial_from_cycle(
    record: CycleRecord, config: CellConfig, truth: str | None
) -> Trial | None:
    """The trial row of a finished cycle, or None when the truth or the
    bowl is unknown."""
    view = record.view
    roles = {station.id: station.role for station in config.stations}
    bowl = BOWLS.get(roles.get(view.target_station or ""))
    if truth not in (GOOD, BAD) or bowl is None:
        return None
    verdict = view.verdict.value if view.verdict else bowl
    return Trial(
        layout=LAYOUT,
        truth=truth,
        verdict=verdict if verdict in (GOOD, BAD) else bowl,
        bowl=bowl,
        grasp_attempts=view.grasp_attempts,
        start_utc=record.start_utc,
        end_utc=record.end_utc,
        predicted_type=view.defect_type or "",
        note="asked" if record.asked else "",
    )


def cycle_logger(
    folder: Path, config: CellConfig | None = None, truth: str | None = None
) -> Callable[[CycleRecord], None]:
    """Logs each cycle and, with ``config`` and a known truth, its trial."""

    def log(record: CycleRecord) -> None:
        log_cycle(record, folder)
        if config is None:
            return
        trial = trial_from_cycle(record, config, read_truth(folder, truth))
        if trial is not None:
            log_trial(trial, folder)

    return log


def timing_logger(folder: Path) -> Timing:
    def log(model: str, device: str, precision: str, ms: float) -> None:
        log_timing(model, device, precision, ms, folder)

    return log


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fake", action="store_true", help="no hardware: fake cell"
    )
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--videos",
        type=Path,
        default=DEFAULT_VIDEOS,
        help="fake mode: folder with overhead.mp4, inspect.mp4, gripper.mp4",
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="fake mode random seed"
    )
    parser.add_argument(
        "--preview-survey",
        action="store_true",
        help="fake mode: run the RGB survey overlay on the overhead feed",
    )
    parser.add_argument(
        "--truth",
        choices=(GOOD, BAD),
        default=None,
        help=f"every block is this kind, for the success rate "
        f"(or {TRUTH_FILE} in the monitor folder)",
    )
    args = parser.parse_args()
    if args.preview_survey and not args.fake:
        parser.error("--preview-survey requires --fake")
    config = load(args.config)

    from shalemaro.hmi.server import create_app

    if args.fake:
        from shalemaro.hmi.fake import build_fake, fake_devices, survey_preview

        folder = Path(tempfile.mkdtemp(prefix="shalemaro-hmi-fake-"))
        orchestrator, _cell, metrics = build_fake(config, folder, args.seed)
        cameras = fake_cameras(args.videos)
        if args.preview_survey:
            add_overlay(OVERHEAD, survey_preview(config))
        extra = fake_devices
        print(f"Fake mode, logs in {folder}")
    else:
        from shalemaro.hmi.metrics import MetricsSource

        folder = monitor_dir()
        cameras = studio_cameras(
            studio_services(config.raw.get(CAMERAS_SECTION))
        )
        try:
            orchestrator = build_station(
                config,
                cameras,
                cycle_logger(folder, config, args.truth),
                timing_logger(folder),
            )
        except StationNotWired as error:
            raise SystemExit(str(error)) from None
        metrics = MetricsSource(folder)
        extra = None

    import uvicorn

    app = create_app(orchestrator, cameras, metrics, extra_devices=extra)
    print(f"HMI on http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
