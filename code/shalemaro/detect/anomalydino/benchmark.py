"""AnomalyDINO vs PatchCore, one model per brick, from lego-t1-dataset.

    cd code && PYTHONPATH=. ~/anomalib-env/bin/python \
        -m shalemaro.detect.anomalydino.benchmark \
        [--camera gripper] [--models anomalydino]

Uses real defect photos in <brick>/test/defect/ when there are any, otherwise
draws fake ones (tape, marker, chip) on the held-out good crops. Adding a new
brick = make_dataset.py with its episode, then run this: nothing else
retrains. Results: <root>/results.csv
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from anomalib.data import Folder
from anomalib.engine import Engine
from anomalib.models import AnomalyDINO, Patchcore

ROOT = Path.home() / "shalemaro-data/lego-t1-dataset"
MODELS = {
    # masking=False: crops are already segmented, and the built-in masking
    # (sklearn PCA) cannot be exported to OpenVINO.
    "anomalydino": lambda: AnomalyDINO(masking=False, visualizer=False),
    "patchcore": lambda: Patchcore(visualizer=False),
}


def fake_defects(base: Path) -> str:
    """Tape, marker or a chip on the middle of each held-out good crop."""
    out = base / "test/defect_fake"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for i, p in enumerate(sorted((base / "test/good").glob("*.png"))):
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        c = (int(w * rng.uniform(0.35, 0.65)), int(h * rng.uniform(0.35, 0.65)))
        kind = i % 3
        if kind == 0:  # tape
            box = cv2.boxPoints((c, (w * 0.35, h * 0.1), rng.uniform(0, 180)))
            layer = img.copy()
            cv2.fillPoly(layer, [box.astype(int)], (200, 200, 190))
            img = cv2.addWeighted(layer, 0.8, img, 0.2, 0)
        elif kind == 1:  # marker scribble
            pts = c + rng.integers(-30, 30, (5, 2))
            cv2.polylines(img, [pts.astype(np.int32)], False, (20, 20, 20), 4)
        else:  # chip: a patch of background colour
            cv2.circle(img, c, 14, tuple(int(v) for v in img[2, 2]), -1)
        cv2.imwrite(str(out / p.name), img)
    return "test/defect_fake"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT, help="dataset folder")
    ap.add_argument("--camera", default="inspect_camera")
    ap.add_argument("--models", default="anomalydino,patchcore")
    args = ap.parse_args()

    rows = []
    for base in sorted(
        p for p in (args.root / args.camera).iterdir() if p.is_dir()
    ):
        real = any((base / "test/defect").glob("*.png"))
        defect = "test/defect" if real else fake_defects(base)
        for name in args.models.split(","):
            make = MODELS[name]
            data = Folder(
                name=base.name,
                root=base,
                normal_dir="train/good",
                normal_test_dir="test/good",
                abnormal_dir=defect,
                train_batch_size=8,
                eval_batch_size=8,
                num_workers=2,
            )
            engine = Engine(
                default_root_dir=args.root / "runs" / args.camera,
                logger=False,
                enable_progress_bar=False,
            )
            model = make()
            t = time.perf_counter()
            engine.fit(model=model, datamodule=data)
            fit_s = time.perf_counter() - t
            metrics = engine.test(model=model, datamodule=data, verbose=False)[
                0
            ]
            rows.append(
                {
                    "camera": args.camera,
                    "brick": base.name,
                    "model": name,
                    "defects": "real" if real else "fake",
                    "image_AUROC": round(metrics["image_AUROC"], 3),
                    "image_F1": round(metrics["image_F1Score"], 3),
                    "fit_s": round(fit_s, 1),
                }
            )
            print(rows[-1])

    df = pd.DataFrame(rows)
    out = args.root / "results.csv"
    df.to_csv(
        out, mode="a", header=not out.exists(), index=False, lineterminator="\n"
    )
    print(df.groupby("model")[["image_AUROC", "image_F1", "fit_s"]].mean())


if __name__ == "__main__":
    main()
