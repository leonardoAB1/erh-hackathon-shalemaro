"""M2: YOLOE visual prompt from one reference box."""
from __future__ import annotations

import json
from pathlib import Path

from common import ROOT, load_yaml
from methods.examples import choose
from methods.yoloe_common import boxes_of, mean_embedding, visual_embedding, yoloe


def fit(train, val, config: dict, out_dir: Path) -> Path:
    del train, val
    config["n_examples"] = 1
    config["one_per_view"] = False
    examples = choose(config)
    artefact = Path(out_dir) / "artefact"
    artefact.mkdir(parents=True, exist_ok=True)
    (artefact / "references.json").write_text(json.dumps(examples, indent=2), encoding="utf-8")
    return artefact


class Detector:
    def __init__(self, config: dict, artefact: Path):
        examples = json.loads((artefact / "references.json").read_text(encoding="utf-8"))
        self.conf = float(config.get("conf", 0.05))
        self.iou = float(config.get("iou", 0.5))
        self.imgsz = int(config.get("imgsz", 640))
        self.device = config.get("device") or None
        self.model = yoloe(config.get("model", "s"))
        embeddings = [
            visual_embedding(self.model, ROOT / example["image"], example["xyxy"], self.imgsz, self.device)
            for example in examples
        ]
        self.model.set_classes(["brick"], mean_embedding(embeddings))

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
    if not (artefact / "references.json").is_file():
        raise SystemExit(f"No references.json in {artefact}")
    return Detector(config, artefact)
