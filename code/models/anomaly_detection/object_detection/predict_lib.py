"""Detect one split and write predictions.jsonl. Shared by train.py and test.py."""
from __future__ import annotations

import json
import time
from pathlib import Path

from common import IMAGE_SUFFIXES, current_bench, load_yaml, records
from methods import get


def predict(run_dir: Path, split: str, out_dir: Path, labels_dir: Path | None = None, conf: float | None = None) -> Path:
    """Load the method from run_dir and write out_dir/predictions.jsonl.

    The first warmup images are still detected. Their latency is marked so the
    score can leave it out of the median and the 95th percentile.
    labels_dir replaces the default <bench>/yolo/<split> folder. conf replaces
    the threshold stored in the run, without rewriting that run.
    """
    run_dir = Path(run_dir)
    out_dir = Path(out_dir)
    config = load_yaml(run_dir / "config.yaml")
    method = config.get("method")
    if not method:
        raise SystemExit(f"{run_dir / 'config.yaml'} has no method.")
    detector = get(method).load(run_dir)
    if conf is not None:
        detector.conf = float(conf)
    warmup = int(config.get("warmup", 10))
    rows = records(split)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = Path(labels_dir) if labels_dir is not None else current_bench() / "yolo" / split
    labels.mkdir(parents=True, exist_ok=True)
    classes = current_bench() / "classes.txt"
    class_name = "brick"
    if classes.is_file():
        text = classes.read_text(encoding="utf-8").strip()
        if text:
            class_name = text.splitlines()[0].strip()
    if labels_dir is None:
        (current_bench() / "yolo" / "classes.txt").write_text(class_name + "\n", encoding="utf-8")
    dest = out_dir / "predictions.jsonl"
    with dest.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(rows):
            started = time.perf_counter()
            boxes, scores = detector.detect(row["image"])
            latency = (time.perf_counter() - started) * 1000
            handle.write(json.dumps({
                "file": row["file"],
                "boxes": boxes,
                "scores": scores,
                "latency_ms": round(latency, 3),
                "warmup": index < warmup,
            }) + "\n")
            yolo = labels / f"{row['image'].stem}.txt"
            lines = []
            for box in boxes:
                cx, cy, bw, bh = box
                lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            yolo.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    print(f"Wrote {dest} ({len(rows)} images)")
    print(f"YOLO labels for makesense.ai: {labels}  (class 0 = {class_name})")
    return dest


def class_name_of(folder: Path) -> str:
    """First line of classes.txt in folder, or 'brick' when that file is absent."""
    classes = Path(folder) / "classes.txt"
    if classes.is_file():
        text = classes.read_text(encoding="utf-8").strip()
        if text:
            return text.splitlines()[0].strip()
    return "brick"


def label_folder(run_dir: Path, images_dir: Path, conf: float | None = None) -> Path:
    """Detect every photo sitting in images_dir and write YOLO txts into images_dir/labels/.

    Photos in subfolders are left alone. classes.txt in images_dir names class 0.
    Scores go to images_dir/predictions.jsonl.
    """
    run_dir = Path(run_dir)
    images_dir = Path(images_dir)
    config = load_yaml(run_dir / "config.yaml")
    method = config.get("method")
    if not method:
        raise SystemExit(f"{run_dir / 'config.yaml'} has no method.")
    if not images_dir.is_dir():
        raise SystemExit(f"No photo folder: {images_dir}")
    photos = sorted(
        path for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not photos:
        raise SystemExit(f"No photos in {images_dir}")
    detector = get(method).load(run_dir)
    if conf is not None:
        detector.conf = float(conf)
    warmup = int(config.get("warmup", 10))
    labels = images_dir / "labels"
    labels.mkdir(parents=True, exist_ok=True)
    class_name = class_name_of(images_dir)
    dest = images_dir / "predictions.jsonl"
    with dest.open("w", encoding="utf-8") as handle:
        for index, image in enumerate(photos):
            started = time.perf_counter()
            boxes, scores = detector.detect(image)
            latency = (time.perf_counter() - started) * 1000
            handle.write(json.dumps({
                "file": image.name,
                "boxes": boxes,
                "scores": scores,
                "latency_ms": round(latency, 3),
                "warmup": index < warmup,
            }) + "\n")
            lines = [
                f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
                for cx, cy, bw, bh in boxes
            ]
            (labels / f"{image.stem}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8",
            )
    used = detector.conf
    print(f"Wrote {dest} ({len(photos)} images, conf {used})")
    print(f"YOLO labels for makesense.ai: {labels}  (class 0 = {class_name})")
    return labels
