"""Show one run's call on the val or test crops. Nothing is written.

    .venv/bin/python anomaly/show.py --run results/anomaly_runs/20261204_140223_patchcore_anomaly
    .venv/bin/python anomaly/show.py --run results/anomaly_runs/<run> --split test

Left is the crop. Right is the same crop with the anomaly map on top: brighter
means the model finds that patch more unusual. The caption line is the folder
you sorted into, the model's call, and the score. A score of 0.5 or more is defect.

Keys: n next, p previous, q quit. Highest scores come first.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from common import build_model, load_yaml


def folder_label(path: str) -> str:
    parts = Path(path).parts
    if "defect" in parts:
        return "defect"
    if "good" in parts:
        return "good"
    return ""


def as_float(value) -> float | None:
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().cpu().reshape(-1)[0]
    return float(value)


def as_map(value) -> np.ndarray | None:
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    heat = np.squeeze(np.asarray(value))
    if heat.ndim != 2:
        return None
    return heat.astype(np.float32)


def overlay(image: np.ndarray, heat: np.ndarray | None) -> np.ndarray:
    if heat is None:
        return image
    heat = cv2.resize(heat, (image.shape[1], image.shape[0]))
    low, high = float(heat.min()), float(heat.max())
    if high > low:
        heat = (heat - low) / (high - low)
    else:
        heat = np.zeros_like(heat)
    colored = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(image, 0.55, colored, 0.45, 0)


def fit(image: np.ndarray, side: int = 420) -> np.ndarray:
    height, width = image.shape[:2]
    scale = side / max(height, width)
    if abs(scale - 1.0) < 0.05:
        return image
    return cv2.resize(image, (max(1, int(width * scale)), max(1, int(height * scale))))


def collect(run: Path, folder: Path) -> list[dict]:
    from anomalib.engine import Engine

    config = load_yaml(run / "config.yaml")
    model = build_model(config["model"])
    trainer = {k: v for k, v in (config.get("trainer") or {}).items() if k in ("accelerator", "devices")}
    engine = Engine(default_root_dir=str(run / "lightning"), logger=False, **trainer)
    batches = engine.predict(model=model, data_path=folder, ckpt_path=run / "model.ckpt")
    rows = []
    for batch in batches or []:
        for item in batch:
            path = str(item.image_path)
            score = as_float(item.pred_score)
            if score is None:
                continue
            call = "defect" if score >= 0.5 else "good"
            label = as_float(getattr(item, "pred_label", None))
            if label is not None:
                call = "defect" if label >= 0.5 else "good"
            rows.append({
                "path": path,
                "truth": folder_label(path),
                "call": call,
                "score": score,
                "heat": as_map(getattr(item, "anomaly_map", None)),
            })
    rows.sort(key=lambda row: row["score"], reverse=True)
    return rows


def show(rows: list[dict]) -> None:
    print(f"{len(rows)} crops, highest score first")
    print("n next, p previous, q quit")
    index = 0
    while True:
        row = rows[index]
        image = cv2.imread(row["path"])
        if image is None:
            raise SystemExit(f"Could not read {row['path']}")
        pair = np.hstack([fit(image), fit(overlay(image, row["heat"]))])
        mark = "DISAGREE" if row["truth"] and row["truth"] != row["call"] else "agree"
        caption = (
            f"{index + 1}/{len(rows)}  folder {row['truth']}  model {row['call']}  "
            f"score {row['score']:.3f}  {mark}  {Path(row['path']).name}"
        )
        print(caption)
        cv2.putText(pair, caption, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.imshow("anomaly", pair)
        key = cv2.waitKey(0) & 0xFF
        if key in (ord("q"), 27):
            break
        if key in (ord("n"), ord(" "), 83, 3):
            index = (index + 1) % len(rows)
        elif key in (ord("p"), 81, 2):
            index = (index - 1) % len(rows)
    cv2.destroyAllWindows()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Look at one anomaly run's calls")
    parser.add_argument("--run", required=True, type=Path, help="results/anomaly_runs/<run>")
    parser.add_argument("--split", default="val", choices=("val", "test"))
    args = parser.parse_args(argv)
    run = args.run
    if not (run / "model.ckpt").is_file():
        raise SystemExit(f"No model.ckpt in {run}")
    config = load_yaml(run / "config.yaml")
    root = Path(config["data"]["root"])
    folder = root / args.split
    if not folder.is_dir():
        raise SystemExit(f"No {args.split} crops in {root}")
    rows = collect(run, folder)
    if not rows:
        raise SystemExit(f"No scores for {folder}")
    show(rows)


if __name__ == "__main__":
    main()
