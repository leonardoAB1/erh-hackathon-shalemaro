"""Step 3: final test on RAW photos = what the station will really do.

    python anomaly/test.py --raw data/raw/inspection/test --run results/anomaly_runs/<run> \
        --detector anomaly/configs/detector.yaml

Per photo:  detector -> best box -> same square crop -> Anomalib model -> score.
Labels come from the folder names (good/ vs defect/) or --manifest (file,label[,brick_id]).

Outputs in <run>/test_<date>/:
    crops/            the exact crops the model judged (look at the mistakes!)
    predictions.csv   one row per photo: label, status, score, prediction
    metrics.json      see the block at the bottom of this file for meanings
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from common import (Detector, build_model, crop_photo, label_from_path, list_images,
                    load_yaml, read_manifest, save_json, stamp)


def metrics_block(rows):
    from sklearn.metrics import average_precision_score, roc_auc_score

    lab = [r for r in rows if r["label"] in ("good", "defect")]
    seen = [r for r in lab if r["status"] == "ok"]
    y = np.array([r["label"] == "defect" for r in seen], int)
    s = np.array([float(r["score"]) for r in seen])
    p = np.array([r["pred"] == "defect" for r in seen], int)
    tp, fp = int(((p == 1) & (y == 1)).sum()), int(((p == 1) & (y == 0)).sum())
    fn, tn = int(((p == 0) & (y == 1)).sum()), int(((p == 0) & (y == 0)).sum())
    both = len(set(y)) == 2
    out = {
        "photos": len(rows), "labelled": len(lab),
        "no_brick_found": sum(r["status"] != "ok" for r in lab),
        "no_brick_found_defect": sum(r["status"] != "ok" and r["label"] == "defect" for r in lab),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "auroc": float(roc_auc_score(y, s)) if both else None,
        "aupr": float(average_precision_score(y, s)) if both else None,
        "defect_recall": tp / (tp + fn) if tp + fn else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "false_reject_rate": fp / (fp + tn) if fp + tn else None,
    }
    r_, p_ = out["defect_recall"], out["precision"]
    out["f1"] = 2 * r_ * p_ / (r_ + p_) if r_ and p_ else 0.0
    # end-to-end: a defect the detector missed is a defect that ships
    n_def = sum(r["label"] == "defect" for r in lab)
    out["defect_recall_end_to_end"] = tp / n_def if n_def else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="raw TEST photo folder")
    ap.add_argument("--run", required=True, help="run folder from train.py")
    ap.add_argument("--detector", required=True, help="detector YAML (same as for crop.py!)")
    ap.add_argument("--manifest", help="optional CSV: file,label[,brick_id]")
    args = ap.parse_args()

    from anomalib.engine import Engine

    raw, run = Path(args.raw), Path(args.run)
    rcfg = load_yaml(run / "config.yaml")
    dcfg = load_yaml(args.detector)
    if (run / "crop_config.yaml").exists():
        old = load_yaml(run / "crop_config.yaml")
        if old.get("crop") != dcfg.get("crop"):
            print("WARNING: crop settings differ from the ones used for training:",
                  old.get("crop"), "vs", dcfg.get("crop"))
    det = Detector(dcfg["detector"])
    manifest = read_manifest(args.manifest) if args.manifest else None
    out = run / f"test_{stamp()}"
    (out / "crops").mkdir(parents=True)

    # 1) detector + crop, keep a row for EVERY photo
    rows = []
    for p in list_images(raw):
        rel = p.relative_to(raw)
        m = manifest.get(rel.as_posix(), {}) if manifest else {}
        label = m.get("label") or label_from_path(rel)
        crops, status, _n_found = crop_photo(det, p, dcfg.get("crop", {}), top1=True)
        row = {"file": rel.as_posix(), "label": label or "", "brick_id": m.get("brick_id", ""),
               "status": status, "score": "", "pred": "", "crop": ""}
        if crops:
            name = rel.as_posix().replace("/", "__").rsplit(".", 1)[0] + ".png"
            cv2.imwrite(str(out / "crops" / name), crops[0][0])
            row["crop"] = name
        rows.append(row)

    # 2) Anomalib on the crops
    if any(r["crop"] for r in rows):
        model = build_model(rcfg["model"])
        engine = Engine(default_root_dir=str(out / "lightning"), logger=False,
                        **{k: v for k, v in rcfg.get("trainer", {}).items() if k in ("accelerator", "devices")})
        preds = engine.predict(model=model, data_path=out / "crops", ckpt_path=run / "model.ckpt")
        by_name = {}
        for b in preds or []:
            for path, sc, lb in zip(b.image_path, b.pred_score.flatten(), b.pred_label.flatten()):
                by_name[Path(path).name] = (float(sc), bool(lb))
        for r in rows:
            if r["crop"] in by_name:
                sc, lb = by_name[r["crop"]]
                r["score"], r["pred"] = f"{sc:.4f}", "defect" if lb else "good"
    for r in rows:  # no brick found: the station must stop/flag, never pass silently
        if r["status"] != "ok":
            r["pred"] = "no_brick"

    with open(out / "predictions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    met = {"photo_level": metrics_block(rows)}
    # brick level: a brick is 'defect' if ANY of its photos is (max score)
    ids = {r["brick_id"] for r in rows if r["brick_id"]}
    if ids:
        agg = []
        for i in ids:
            rs = [r for r in rows if r["brick_id"] == i]
            ok = [r for r in rs if r["status"] == "ok"]
            best = max(ok, key=lambda r: float(r["score"])) if ok else rs[0]
            agg.append({**best, "status": "ok" if ok else best["status"]})
        met["brick_level"] = metrics_block(agg)
    save_json(met, out / "metrics.json")
    print(json_pretty(met))
    print("results:", out)


def json_pretty(d):
    import json
    return json.dumps(d, indent=2)


if __name__ == "__main__":
    main()

# Metric meanings
#   no_brick_found         photos where the detector found nothing -> reported, not hidden
#   defect_recall          of defective bricks the model SAW, share flagged
#   defect_recall_end_to_end  same, but detector misses count as escapes (the honest number)
#   false_reject_rate      share of good bricks wrongly rejected (scrap cost)
#   precision              of bricks flagged, share really defective
#   auroc / aupr           threshold-free ranking quality (0.5 / defect share = random)
