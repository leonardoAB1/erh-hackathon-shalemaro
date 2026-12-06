"""M5: fine-tuned YOLO26n on the labelled bench photos."""
from __future__ import annotations

import shutil
from pathlib import Path

from common import PROJECT, ROOT, load_yaml, save_yaml
from methods.yoloe_common import boxes_of


def _link_split(rows: list[dict], folder: Path, split: str) -> None:
    images = folder / "images" / split
    labels = folder / "labels" / split
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    for row in rows:
        image = images / row["image"].name
        label = labels / f"{row['image'].stem}.txt"
        if image.exists() or image.is_symlink():
            image.unlink()
        image.symlink_to(row["image"].resolve())
        if row["labelled"]:
            label.write_text(row["label"].read_text(encoding="utf-8"), encoding="utf-8")
        else:
            label.write_text("", encoding="utf-8")


def fit(train, val, config: dict, out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    raw = Path(config.get("model", "weights/yolo26n.pt"))
    if raw.is_absolute():
        weights = raw
    else:
        weights = next(
            (base / raw for base in (ROOT, PROJECT) if (base / raw).is_file()),
            PROJECT / raw,
        )
    if not weights.is_file():
        raise SystemExit(f"M5 weights not found: {weights}. Place the file there before training.")
    labelled = [row for row in train if row["labelled"]]
    n = int(config.get("n_photos", len(labelled)))
    chosen = labelled[:n]
    if len(chosen) < n:
        print(f"M5: only {len(chosen)} labelled train photos, fewer than n_photos={n}.")
    val_rows = [row for row in val if row["labelled"]]
    data = out_dir / "dataset"
    _link_split(chosen, data, "train")
    _link_split(val_rows, data, "val")
    data_yaml = data / "data.yaml"
    save_yaml(data_yaml, {
        "path": str(data.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {0: "brick"},
    })
    from ultralytics import YOLO
    model = YOLO(str(weights))
    train_args = {
        "data": str(data_yaml),
        "epochs": int(config.get("epochs", 30)),
        "imgsz": int(config.get("imgsz", 640)),
        "batch": int(config.get("batch", 8)),
        "device": config.get("device") or None,
        "project": str(out_dir),
        "name": "train",
        "exist_ok": True,
        "patience": int(config.get("patience", 20)),
        "workers": int(config.get("workers", 0)),
        "hsv_h": float(config.get("hsv_h", 0)),
        "hsv_s": float(config.get("hsv_s", 0)),
        "hsv_v": float(config.get("hsv_v", 0)),
        "flipud": float(config.get("flipud", 0)),
        "fliplr": float(config.get("fliplr", 0)),
        "verbose": False,
    }
    frozen = int(config.get("freeze") or 0)
    if frozen:
        train_args["freeze"] = frozen
    model.train(**train_args)
    best = out_dir / "train" / "weights" / "best.pt"
    if not best.is_file():
        raise SystemExit(f"M5 training did not write {best}")
    artefact = out_dir / "artefact"
    artefact.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, artefact / "best.pt")
    return artefact


class Detector:
    def __init__(self, config: dict, weights: Path):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        self.conf = float(config.get("conf", 0.25))
        self.iou = float(config.get("iou", 0.45))
        self.max_det = int(config.get("max_det", 1))
        self.imgsz = int(config.get("imgsz", 640))
        self.device = config.get("device") or None

    def detect(self, image) -> tuple[list[list[float]], list[float]]:
        result = self.model.predict(
            str(image), conf=self.conf, iou=self.iou, max_det=self.max_det,
            imgsz=self.imgsz, device=self.device, verbose=False,
        )[0]
        return boxes_of(result)


def load(run_dir) -> Detector:
    run_dir = Path(run_dir)
    config = load_yaml(run_dir / "config.yaml")
    weights = run_dir / "artefact" / "best.pt"
    if not weights.is_file():
        raise SystemExit(f"M5 weights not found: {weights}")
    return Detector(config, weights)
