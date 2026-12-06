"""M1: YOLOE text prompt. Nothing is fine-tuned. The run keeps a copy of the weights."""
from __future__ import annotations

import shutil
from pathlib import Path

from common import load_yaml, model_path
from methods.yoloe_common import boxes_of, yoloe


def fit(train, val, config: dict, out_dir: Path) -> Path:
    del train, val
    artefact = Path(out_dir) / "artefact"
    artefact.mkdir(parents=True, exist_ok=True)
    weights = model_path(config.get("model", "s"))
    shutil.copy2(weights, artefact / weights.name)
    return artefact


class Detector:
    def __init__(self, config: dict):
        self.conf = float(config.get("conf", 0.05))
        self.iou = float(config.get("iou", 0.5))
        self.imgsz = int(config.get("imgsz", 640))
        self.device = config.get("device") or None
        self.model = yoloe(config.get("model", "s"))
        self.model.set_classes([str(config.get("prompt", "brick"))])

    def detect(self, image) -> tuple[list[list[float]], list[float]]:
        result = self.model.predict(
            str(image), conf=self.conf, iou=self.iou, imgsz=self.imgsz,
            device=self.device, verbose=False,
        )[0]
        return boxes_of(result)


def load(run_dir) -> Detector:
    run_dir = Path(run_dir)
    config = load_yaml(run_dir / "config.yaml")
    artefact = run_dir / "artefact"
    if not artefact.is_dir():
        raise SystemExit(f"No artefact in {run_dir}")
    return Detector(config)
