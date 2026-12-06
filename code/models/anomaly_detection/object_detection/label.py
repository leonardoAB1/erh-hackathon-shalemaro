"""Write YOLO labels for photos that sit directly in a camera folder.

Uses the latest finished run of that method and camera. It does not train.

    .venv/bin/python hackathon/detection/label.py --method m3 --photos hackathon/train/detection/anomaly --conf 0.02

Labels land in <photos>/<camera>/labels/<photo>.txt. Class 0 is the first line
of <photos>/<camera>/classes.txt. One camera:

    .venv/bin/python hackathon/detection/label.py --method m3 --photos hackathon/train/detection/anomaly --camera wrist
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import CAMERAS, method_runs
from predict_lib import label_folder


def latest_run(method: str, camera: str) -> Path:
    """Newest results/runs/<camera>/<method>/<stamp>/ that has a config and an artefact."""
    folder = method_runs(method, camera)
    runs = [
        path for path in folder.iterdir()
        if path.is_dir()
        and not path.name.startswith(".")
        and (path / "config.yaml").is_file()
        and (path / "artefact").is_dir()
    ] if folder.is_dir() else []
    if not runs:
        raise SystemExit(
            f"No finished {method} run for {camera}. Train it first:\n"
            f"  .venv/bin/python hackathon/detection/train.py --method {method} --camera {camera} --data few_shot"
        )
    return sorted(runs)[-1]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Label a folder of photos with a finished run")
    parser.add_argument("--method", required=True, choices=("m1", "m2", "m3", "m5"))
    parser.add_argument("--photos", required=True, type=Path, help="folder whose children are inspection, top, wrist")
    parser.add_argument("--camera", choices=CAMERAS, help="one camera; default is every camera folder that exists")
    parser.add_argument("--conf", type=float, help="box threshold; default is the threshold saved in the run")
    parser.add_argument("--run", type=Path, help="use this run instead of the latest; only with --camera")
    args = parser.parse_args(argv)

    photos = args.photos
    if not photos.is_dir():
        raise SystemExit(f"No photo folder: {photos}")
    if args.run is not None and not args.camera:
        raise SystemExit("--run needs --camera, because each camera has its own model.")
    cameras = (args.camera,) if args.camera else tuple(
        name for name in CAMERAS if (photos / name).is_dir()
    )
    if not cameras:
        raise SystemExit(f"No camera folders in {photos}. Expected: {', '.join(CAMERAS)}.")

    for camera in cameras:
        run = args.run if args.run is not None else latest_run(args.method, camera)
        if not run.is_dir():
            raise SystemExit(f"Run not found: {run}")
        print(f"{args.method} {camera}: {run}")
        label_folder(run, photos / camera, conf=args.conf)


if __name__ == "__main__":
    main()
