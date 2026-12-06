"""Build Anomalib crops, and crop a live frame the same way.

Normal photos are the labelled detection set. Anomalous photos are the labelled
anomaly set. Each camera gets:

    hackathon/train/data/anomalib/<camera>/normal/train/
    hackathon/train/data/anomalib/<camera>/normal/val/
    hackathon/train/data/anomalib/<camera>/anomalous/

The crop is a square around the box. Pixels outside the box are black. The side
stays the size it had in the photo. Run it yourself:

    .venv/bin/python hackathon/anomaly/crop.py
    .venv/bin/python hackathon/anomaly/crop.py --camera wrist --pad 0.05

Online, load that camera's M5 once, then crop the one predicted box with the
same function. predict uses conf=0.25, iou=0.45, max_det=1.

    from anomaly.crop import masked_crop, yolo_to_xyxy
    boxes, _scores = detector.detect(frame)
    if boxes:
        xyxy = yolo_to_xyxy(boxes[0], frame.shape[1], frame.shape[0])
        crop = masked_crop(frame, xyxy, pad=0.05)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CAMERAS = ("inspection", "top", "wrist")
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
NORMAL_ROOT = ROOT / "train" / "data" / "detection" / "labeled"
ANOMALOUS_ROOT = ROOT / "train" / "data" / "anomaly" / "labeled"
OUT_ROOT = ROOT / "train" / "data" / "anomalib"


def yolo_to_xyxy(box, width: int, height: int) -> tuple[float, float, float, float]:
    """cx, cy, w, h in 0..1 -> x1, y1, x2, y2 in pixels."""
    cx, cy, bw, bh = (float(v) for v in box)
    return (
        (cx - bw / 2) * width,
        (cy - bh / 2) * height,
        (cx + bw / 2) * width,
        (cy + bh / 2) * height,
    )


def read_yolo_boxes(path: Path, width: int, height: int) -> list[tuple[float, float, float, float]]:
    """Pixel boxes from a YOLO txt. A class-name file such as labels.txt yields none."""
    if not path.is_file():
        return []
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            boxes.append(yolo_to_xyxy(parts[1:5], width, height))
        except ValueError:
            continue
    return boxes


def masked_crop(img: np.ndarray, xyxy, pad: float = 0.05) -> np.ndarray:
    """Square around the box. Everything outside the box is black. Native size.

    pad is a fraction of the longer side, added on every side of the square.
    The brick rectangle stays in colour, including defects on its edge.
    """
    x1, y1, x2, y2 = (float(v) for v in xyxy)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * (1 + 2 * pad)
    half = side / 2
    left, top = int(round(cx - half)), int(round(cy - half))
    right, bottom = int(round(cx + half)), int(round(cy + half))
    height, width = img.shape[:2]
    canvas = cv2.copyMakeBorder(
        img,
        max(0, -top),
        max(0, bottom - height),
        max(0, -left),
        max(0, right - width),
        cv2.BORDER_CONSTANT,
        value=(0, 0, 0),
    )
    origin_x = left + max(0, -left)
    origin_y = top + max(0, -top)
    crop = canvas[origin_y : origin_y + (bottom - top), origin_x : origin_x + (right - left)].copy()
    crop_h, crop_w = crop.shape[:2]
    box_x1 = int(round(x1 - left))
    box_y1 = int(round(y1 - top))
    box_x2 = int(round(x2 - left))
    box_y2 = int(round(y2 - top))
    mask = np.zeros((crop_h, crop_w), dtype=np.uint8)
    xa, ya = max(0, box_x1), max(0, box_y1)
    xb, yb = min(crop_w, box_x2), min(crop_h, box_y2)
    if xb > xa and yb > ya:
        mask[ya:yb, xa:xb] = 255
    crop[mask == 0] = 0
    return crop


def _photos(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise SystemExit(f"No photo folder: {folder}")
    photos = sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not photos:
        raise SystemExit(f"No photos in {folder}")
    return photos


def _clear_images(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for path in folder.iterdir():
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            path.unlink()


def _write_split(photos: list[Path], dest: Path, pad: float) -> tuple[int, int]:
    """Crop every labelled box. Returns (crops written, photos with no box)."""
    _clear_images(dest)
    written = 0
    missed = 0
    for image_path in photos:
        img = cv2.imread(str(image_path))
        if img is None:
            raise SystemExit(f"Could not read {image_path}")
        height, width = img.shape[:2]
        boxes = read_yolo_boxes(image_path.parent / "labels" / f"{image_path.stem}.txt", width, height)
        if not boxes:
            missed += 1
            continue
        for index, box in enumerate(boxes, start=1):
            name = image_path.stem if len(boxes) == 1 else f"{image_path.stem}_{index}"
            cv2.imwrite(str(dest / f"{name}.png"), masked_crop(img, box, pad))
            written += 1
    return written, missed


def build(cameras: tuple[str, ...], pad: float, out_root: Path) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "crop.yaml").write_text(
        yaml.safe_dump({"pad": pad, "mask": "black outside the box", "size": "native"}, sort_keys=False),
        encoding="utf-8",
    )
    for camera in cameras:
        normal = NORMAL_ROOT / camera
        anomalous = ANOMALOUS_ROOT / camera
        print(f"{camera}")
        for split in ("train", "val"):
            written, missed = _write_split(
                _photos(normal / split),
                out_root / camera / "normal" / split,
                pad,
            )
            print(f"  normal/{split}: {written} crops, {missed} photos with no box")
        written, missed = _write_split(_photos(anomalous), out_root / camera / "anomalous", pad)
        print(f"  anomalous: {written} crops, {missed} photos with no box")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Crop labelled bricks into Anomalib folders")
    parser.add_argument("--camera", choices=CAMERAS, help="one camera; default is inspection, top, and wrist")
    parser.add_argument("--pad", type=float, default=0.05, help="margin as a fraction of the longer side")
    parser.add_argument("--out", type=Path, default=OUT_ROOT)
    args = parser.parse_args(argv)
    if args.pad < 0:
        raise SystemExit("--pad must be >= 0")
    cameras = (args.camera,) if args.camera else CAMERAS
    build(cameras, args.pad, args.out)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
