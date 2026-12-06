"""Score one finished run on the test split. A run is tested once.

    .venv/bin/python detection/test.py --run results/runs/inspection/m3/<run>

Reads run/config.yaml and run/artefact/. Refuses when run/test/ already exists.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import load_yaml, use_camera
from evaluate import print_report, score_run
from predict_lib import predict


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Test one run, once")
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args(argv)
    run = args.run
    if not run.is_dir():
        raise SystemExit(f"Run not found: {run}")
    test_dir = run / "test"
    if test_dir.exists():
        raise SystemExit(f"{test_dir} already exists. A run is tested once.")
    if not (run / "config.yaml").is_file():
        raise SystemExit(f"No config.yaml in {run}")
    if not (run / "artefact").is_dir():
        raise SystemExit(f"No artefact in {run}")
    config = load_yaml(run / "config.yaml")
    if not config.get("method"):
        raise SystemExit(f"{run / 'config.yaml'} has no method.")
    use_camera(str(config.get("camera") or "inspection"), config.get("dataset") or "few_shot")

    partial = run / ".test_partial"
    if partial.exists():
        shutil.rmtree(partial)
    try:
        predict(run, "test", partial)
        report = score_run(partial)
    except (Exception, SystemExit):
        shutil.rmtree(partial, ignore_errors=True)
        raise
    partial.rename(test_dir)
    print_report(test_dir, report)


if __name__ == "__main__":
    main()
