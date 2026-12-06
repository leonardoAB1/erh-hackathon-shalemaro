"""The whole cycle without the HMI: a fallback for the demo.

Per brick: the VLA picks in Studio (by hand: Play, then Stop), Marina's
fusion inspector judges the held brick on the inspect camera, place_bin
drops it in the good or bad bin and folds into the VLA rest pose.

Run from the repo root with Studio's python, a person at the arm:

    PY=~/physical-ai-studio/application/backend/.venv/bin/python
    $PY scripts/demo_cycle.py

Ctrl+C in a move stops the arm and releases torque (hold the arm).
"""

import subprocess
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(CODE))
from shalemaro.detect.fusion import FusionDetector  # noqa: E402
from shalemaro.detect.result import SKIPPED  # noqa: E402
from shalemaro.perception.cameras import INSPECT, STUDIO_SERVICES  # noqa: E402

FUSION_CONFIG = (
    CODE / "models/anomaly_detection/fusion_inspector/configs/fusion.yaml"
)
FRAMES, MIN_JUDGED = 15, 2


def place(*args: str) -> None:
    """place_bin on the arm: ends at the VLA rest pose."""
    cmd = [sys.executable, "-m", "shalemaro.policy.place_bin", "--go", *args]
    subprocess.run(cmd, cwd=CODE, check=True)


def inspect() -> str | None:
    """good or bad for the brick held in front of the inspect camera, or
    None when too few frames could be judged. Like the fusion rule: the
    worst judged frame decides."""
    from physicalai.capture import ColorMode, SharedCamera

    detector = FusionDetector.from_config(
        FUSION_CONFIG, "inspection", "GPU", "openvino"
    )
    camera = SharedCamera(
        service_name=STUDIO_SERVICES[INSPECT], color_mode=ColorMode.BGR
    )
    camera.connect(timeout=5.0)  # Studio's camera publisher, shared
    try:
        results = [
            detector.infer(np.asarray(camera.read(timeout=2.0).data), None)
            for _ in range(FRAMES)
        ]
    finally:
        camera.disconnect()
    judged = [r for r in results if r.defect_type not in SKIPPED]
    print(
        f"{len(judged)}/{FRAMES} frames judged, scores",
        [round(r.score, 2) for r in judged],
    )
    if len(judged) < MIN_JUDGED:
        return None
    return "bad" if any(r.label == "bad" for r in judged) else "good"


def main() -> None:
    place("--home")
    while True:
        cmd = input(
            "\nStudio: Run model -> Play ('pick up the lego brick')."
            " When it holds the brick up: Stop, close the page."
            "\nEnter = go on, q = quit: "
        )
        if cmd.strip() == "q":
            return
        try:
            bin_name = inspect()
        except Exception as error:  # camera busy or model missing
            print("inspection failed:", error)
            bin_name = None
        print("verdict:", bin_name)
        while bin_name not in ("good", "bad"):
            bin_name = input("Unsure: which bin, good or bad? ").strip()
        place("--bin", bin_name)


if __name__ == "__main__":
    main()
