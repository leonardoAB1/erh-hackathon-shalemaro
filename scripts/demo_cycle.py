"""The whole cycle without the HMI or Studio's server: a demo fallback.

Per brick: the VLA model picks (``vla_pick``, Enter stops it once the
brick is held up), Marina's fusion detector judges it on the inspect
camera, place_bin drops it in the good or bad bin and folds into the VLA
rest pose.

Run from the repo root with Studio's python, Studio's robot page and the
HMI closed, a person at the arm:

    PY=~/physical-ai-studio/application/backend/.venv/bin/python
    $PY scripts/demo_cycle.py [--model <studio model id>]

Ctrl+C in a move stops the arm and releases torque (hold the arm).
"""

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

CODE = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(CODE))
from shalemaro.detect.fusion import FusionDetector  # noqa: E402
from shalemaro.detect.result import SKIPPED  # noqa: E402
from shalemaro.policy import vla_pick  # noqa: E402
from shalemaro.policy.place_bin import connect  # noqa: E402

FUSION_CONFIG = (
    CODE / "models/anomaly_detection/fusion_inspector/configs/fusion.yaml"
)
INSPECT_INPUT = "images.inspect camera"
FRAMES, MIN_JUDGED = 15, 2
READ_TIMEOUT_S = 2.0


def place(*args: str) -> None:
    """place_bin on the arm: ends at the VLA rest pose."""
    cmd = [sys.executable, "-m", "shalemaro.policy.place_bin", "--go", *args]
    subprocess.run(cmd, cwd=CODE, check=True)


def inspect(detector: Any, camera: Any) -> str | None:
    """good or bad for the brick held in front of the inspect camera, or
    None when too few frames could be judged. Like the fusion rule: the
    worst judged frame decides."""
    results = []
    for _ in range(FRAMES):
        rgb = np.asarray(camera.read(timeout=READ_TIMEOUT_S).data)
        results.append(
            detector.infer(np.ascontiguousarray(rgb[..., ::-1]), None)
        )
    judged = [r for r in results if r.defect_type not in SKIPPED]
    print(
        f"{len(judged)}/{FRAMES} frames judged, scores",
        [round(r.score, 2) for r in judged],
    )
    if len(judged) < MIN_JUDGED:
        return None
    return "bad" if any(r.label == "bad" for r in judged) else "good"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default=vla_pick.DEFAULT_MODEL)
    args = ap.parse_args()
    model = vla_pick.load_model(args.model)
    detector = FusionDetector.from_config(
        FUSION_CONFIG, "inspection", "GPU", "openvino"
    )
    cameras = vla_pick.open_cameras()
    place("--home")
    while input("\nBrick in the pick area? Enter = pick, q = quit: ") != "q":
        robot = connect("normalized")
        try:
            vla_pick.run(model, robot, cameras)
        finally:
            robot.disconnect()  # keeps torque on: the brick stays held
        try:
            bin_name = inspect(detector, cameras[INSPECT_INPUT])
        except Exception as error:  # camera lost or model missing
            print("inspection failed:", error)
            bin_name = None
        print("verdict:", bin_name)
        while bin_name not in ("good", "bad"):
            bin_name = input("Unsure: which bin, good or bad? ").strip()
        place("--bin", bin_name)


if __name__ == "__main__":
    main()
