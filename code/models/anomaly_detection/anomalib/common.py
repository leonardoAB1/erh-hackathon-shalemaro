"""Shared pieces for the Anomalib pipeline (inspection camera).

The SAME detector + SAME crop function are used by crop.py (training data)
and test.py (raw test photos). If they differed, the anomaly model would be
tested on crops that look different from the ones it learned "good" from.
"""
from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
GOOD_NAMES = {"good", "ok", "normal"}  # folder names that mean "no defect"


# ----------------------------------------------------------------- files
def load_yaml(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def save_yaml(data: dict, path: str | Path) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def save_json(data, path: str | Path) -> None:
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def list_images(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXT)


def label_from_path(rel: Path) -> str | None:
    """'good' if any folder is good/ok/normal, 'defect' if any other known word,
    None if the path carries no label (e.g. unlabelled photos)."""
    parts = [p.lower() for p in rel.parts[:-1]]
    if any(p in GOOD_NAMES for p in parts):
        return "good"
    if any(p in {"defect", "bad", "anomaly", "abnormal"} for p in parts):
        return "defect"
    return None


def read_manifest(path: str | Path) -> dict[str, dict]:
    """Optional CSV: file,split,label[,brick_id,...]. 'file' is relative to --src."""
    with open(path, newline="") as f:
        return {row["file"]: row for row in csv.DictReader(f)}


def stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# ----------------------------------------------------------------- crop
def square_crop(img: np.ndarray, box, pad: float = 0.15, size: int | None = 256) -> np.ndarray:
    """Square crop around box (x1,y1,x2,y2 in pixels).

    pad  : extra margin as a fraction of the longer box side (keeps edges/corners
           of the brick inside the crop - defects on the edge must stay visible).
    size : output side in pixels. None keeps the square at its size in the photo.
    Parts outside the photo are filled with the border colour (no black bars,
    which a model could learn as 'normal' or 'abnormal').
    """
    x1, y1, x2, y2 = map(float, box)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * (1 + 2 * pad)
    half = side / 2
    a, b = int(round(cx - half)), int(round(cy - half))
    c, d = int(round(cx + half)), int(round(cy + half))
    h, w = img.shape[:2]
    padded = cv2.copyMakeBorder(
        img, max(0, -b), max(0, d - h), max(0, -a), max(0, c - w), cv2.BORDER_REPLICATE
    )
    a2, b2 = a + max(0, -a), b + max(0, -b)
    crop = padded[b2 : b2 + (d - b), a2 : a2 + (c - a)]
    if not size:
        return crop
    return cv2.resize(crop, (int(size), int(size)), interpolation=cv2.INTER_AREA)


# ----------------------------------------------------------------- detector
class Detector:
    """Finds bricks in a photo. Three modes (set in the detector YAML):

    yolo   : your fine-tuned YOLO / YOLO26 weights (M5).            weights: path.pt
    yoloe  : YOLOE with a text prompt (M1).                          weights + prompt
    labels : read the YOLO .txt label next to each photo (or in labels_dir).
             Use only to build clean TRAINING crops; never for the final test,
             because at the station there are no hand labels.
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.mode = cfg.get("mode", "yolo")
        self.conf = float(cfg.get("conf", 0.25))
        self.imgsz = int(cfg.get("imgsz", 640))
        self.device = cfg.get("device")  # "mps", "cpu", 0 ... None = auto
        self.min_area = float(cfg.get("min_area_frac", 0.0))  # drop tiny boxes
        self.model = None
        if self.mode in ("yolo", "yoloe"):
            from ultralytics import YOLO, YOLOE

            weights = cfg["weights"]
            if self.mode == "yoloe":
                self.model = YOLOE(weights)
                names = [cfg.get("prompt", "a yellow toy brick")]
                self.model.set_classes(names, self.model.get_text_pe(names))
            else:
                self.model = YOLO(weights)
        elif self.mode != "labels":
            raise ValueError(f"unknown detector mode {self.mode}")

    def __call__(self, img_path: Path, img: np.ndarray) -> list[tuple[list[float], float]]:
        """Return [(box_xyxy_pixels, score), ...] sorted best first."""
        h, w = img.shape[:2]
        if self.mode == "labels":
            out = self._from_labels(img_path, w, h)
        else:
            r = self.model.predict(
                img, conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False
            )[0]
            out = [
                (b.tolist(), float(s))
                for b, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())
            ]
        if self.min_area:
            out = [o for o in out if (o[0][2] - o[0][0]) * (o[0][3] - o[0][1]) >= self.min_area * w * h]
        return sorted(out, key=lambda o: -o[1])

    def _from_labels(self, img_path: Path, w: int, h: int):
        ld = self.cfg.get("labels_dir")
        txt = (Path(ld) / (img_path.stem + ".txt")) if ld else img_path.with_suffix(".txt")
        if not txt.exists():
            return []
        out = []
        for line in txt.read_text().split("\n"):
            v = line.split()
            if len(v) >= 5:
                cx, cy, bw, bh = map(float, v[1:5])
                out.append(([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h], 1.0))
        return out


def crop_photo(det, img_path: Path, crop_cfg: dict, top1: bool):
    """Detect + crop one photo.

    Returns (crops, status, n_found). crops is a list of (image, box_xyxy, score).
    top1 keeps only the highest score. n_found is how many boxes the detector
    returned before that cut, so a photo of several bricks is still visible
    when only one crop is saved.
    """
    img = cv2.imread(str(img_path))
    if img is None:
        return [], "unreadable", 0
    found = det(img_path, img)
    if not found:
        return [], "no_detection", 0  # COUNTED later, never silently skipped
    n_found = len(found)
    if top1:
        found = found[:1]
    pad, size = float(crop_cfg.get("pad", 0.15)), crop_cfg.get("size")
    crops = [(square_crop(img, b, pad, int(size) if size else None), b, s) for b, s in found]
    return crops, "ok", n_found


# ----------------------------------------------------------------- anomalib
def build_model(model_cfg: dict):
    """model_cfg = {'name': 'Patchcore', 'params': {...}, 'image_size': 256}."""
    from anomalib.models import get_model

    from anomalib.metrics import AUROC, Evaluator, F1Score

    params = dict(model_cfg.get("params") or {})
    # Image-level metrics only: we label "defect / good" per crop, we have no pixel masks.
    # (Some models' default evaluator asks for masks and crashes without them.)
    evaluator = Evaluator(test_metrics=[
        AUROC(fields=["pred_score", "gt_label"], prefix="image_"),
        F1Score(fields=["pred_label", "gt_label"], prefix="image_"),
    ])
    model = get_model(model_cfg["name"], evaluator=evaluator, **params)
    size = model_cfg.get("image_size")
    if size:  # resize inside the model so train and test share it
        try:
            model.pre_processor = model.configure_pre_processor(image_size=(size, size))
        except TypeError:
            pass  # a few models fix their own size (e.g. Glass input_shape)
    return model
