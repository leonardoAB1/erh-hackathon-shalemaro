"""Run the operator HMI.

    pixi run hmi --fake                  # laptop, no hardware
    scripts/hmi.sh                       # station, with Studio's Python

Without ``--fake`` the cameras are Studio's shared-memory streams and the
cell comes from ``build_station``. Ctrl+C sends an emergency stop.
"""

import argparse
import tempfile
from collections.abc import Callable
from pathlib import Path

from shalemaro.bench.paths import monitor_dir
from shalemaro.config import DEFAULT_CONFIG, CellConfig, load
from shalemaro.orchestrator import (
    CycleRecord,
    Orchestrator,
    Timing,
    log_cycle,
    log_timing,
)
from shalemaro.perception.cameras import (
    CameraSource,
    fake_cameras,
    studio_cameras,
)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
CAMERAS_SECTION = "cameras"
"""Optional ``[cameras]`` table in station.toml: camera name to Studio
service name, overriding ``perception.cameras.STUDIO_SERVICES``."""


class StationNotWired(RuntimeError):
    pass


def build_station(
    config: CellConfig,
    cameras: dict[str, CameraSource],
    on_cycle: Callable[[CycleRecord], None],
    on_timing: Timing,
) -> Orchestrator:
    """INTEGRATION HOOK: the real cell and skills.

    Build the ``Cell`` (survey, grasp check, identify, inspect, emergency
    stop) on ``cameras``, and the skills per motion step: ``{Step.PICK:
    (learned, fallback), Step.PLACE: (...), Step.HOME: (None, taught)}``.
    Then return::

        Orchestrator(
            config, cell, skills,
            on_cycle=on_cycle,
            on_timing=on_timing,
            on_set_device=detector.set_device,
        )
    """
    raise StationNotWired(
        "The station cell and skills are not wired yet: fill in "
        "shalemaro.hmi.__main__.build_station once the perception, IK, "
        "Studio bridge and detector PRs land. Use --fake meanwhile."
    )


def cycle_logger(folder: Path) -> Callable[[CycleRecord], None]:
    def log(record: CycleRecord) -> None:
        log_cycle(record, folder)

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
        "--seed", type=int, default=None, help="fake mode random seed"
    )
    args = parser.parse_args()
    config = load(args.config)

    from shalemaro.hmi.server import create_app

    if args.fake:
        from shalemaro.hmi.fake import build_fake, fake_devices

        folder = Path(tempfile.mkdtemp(prefix="shalemaro-hmi-fake-"))
        orchestrator, _cell, metrics = build_fake(config, folder, args.seed)
        cameras = fake_cameras()
        extra = fake_devices
        print(f"Fake mode, logs in {folder}")
    else:
        from shalemaro.hmi.metrics import MetricsSource

        folder = monitor_dir()
        cameras = studio_cameras(config.raw.get(CAMERAS_SECTION))
        try:
            orchestrator = build_station(
                config, cameras, cycle_logger(folder), timing_logger(folder)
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
