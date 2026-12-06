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
``bad``), read every cycle, to switch between batches without a restart,
or the truth buttons on the HMI, which write that same file.
"""

import argparse
import tempfile
from collections.abc import Callable
from pathlib import Path

from shalemaro.bench.paths import data_dir, monitor_dir
from shalemaro.bench.trials import BAD, GOOD
from shalemaro.bench.weekend import WeekendCache
from shalemaro.config import DEFAULT_CONFIG, CellConfig, load, poses_path
from shalemaro.hmi.truth import TRUTH_FILE, TruthFile, cycle_logger
from shalemaro.orchestrator import (
    CycleRecord,
    Orchestrator,
    Timing,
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
    config = load(args.config, poses_path())

    from shalemaro.hmi.server import create_app

    if args.fake:
        from shalemaro.hmi.fake import build_fake, fake_devices, survey_preview

        folder = Path(tempfile.mkdtemp(prefix="shalemaro-hmi-fake-"))
        orchestrator, _cell, metrics = build_fake(config, folder, args.seed)
        cameras = fake_cameras(args.videos)
        if args.preview_survey:
            add_overlay(OVERHEAD, survey_preview(config))
        from shalemaro.hmi.fake_weekend import write_fake_weekend

        extra = fake_devices
        weekend_root = folder / "weekend"
        write_fake_weekend(weekend_root, args.seed)
        weekend = WeekendCache(weekend_root)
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
        orchestrator.truth = TruthFile(folder, args.truth)
        metrics = MetricsSource(folder)
        extra = None
        weekend = WeekendCache(data_dir())

    import uvicorn

    app = create_app(
        orchestrator, cameras, metrics, extra_devices=extra, weekend=weekend
    )
    print(f"HMI on http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
