"""Step 2: train one Anomalib model on crops (good only) and score it on VAL.

    python anomaly/train.py --data data/anomaly/yellow_O1 --config anomaly/configs/patchcore.yaml
    python anomaly/train.py --data hackathon/train/data/anomalib/inspection --config anomaly/configs/patchcore.yaml

Expected crop folder (made by crop.py):
    data/anomaly/yellow_O1/
        train/good/   <- the ONLY thing the model learns from
        val/good/     <- used to set the threshold and report val metrics
        val/defect/   <- (strongly recommended) real defects for the threshold
        test/...      <- NOT touched here. test.py uses RAW photos instead.

Anomalib calls its evaluation split "test". Here we point Anomalib's "test" at
OUR val folders, so the real test set stays unseen until test.py.

Output: results/anomaly_runs/<date>_<model>_<dataset>/
    config.yaml   everything needed to rebuild the model (model + data paths)
    model.ckpt    trained weights (memory bank / network) + threshold + normalisation
    val_metrics.json
"""
import argparse
import shutil
from pathlib import Path

from common import build_model, load_yaml, save_json, save_yaml, stamp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="crop dataset folder (from crop.py)")
    ap.add_argument("--config", required=True, help="model YAML from anomaly/configs/")
    ap.add_argument("--runs", default="results/anomaly_runs")
    ap.add_argument("--name", help="extra tag in the run folder name")
    args = ap.parse_args()

    from anomalib.data import Folder
    from anomalib.engine import Engine

    data = Path(args.data).resolve()
    cfg = load_yaml(args.config)
    m = cfg["model"]
    tag = "_".join(x for x in [stamp(), m["name"].lower(), data.name, args.name] if x)
    run = Path(args.runs) / tag
    run.mkdir(parents=True, exist_ok=True)

    # Station crops use train/good, val/good, val/defect.
    # The hackathon cameras use train/ (all normal) and val/ (all anomalous).
    if (data / "train" / "good").is_dir():
        has_defects = (data / "val" / "defect").is_dir() and any((data / "val" / "defect").iterdir())
        if not has_defects:
            print("WARNING: no val/defect crops. The threshold can't be tuned on real defects;"
                  " AUROC/F1 on val will be meaningless. Add even 10-20 defect crops.")
        normal_dir, normal_test_dir = "train/good", "val/good"
        abnormal_dir = "val/defect" if has_defects else None
    elif (data / "train").is_dir() and any((data / "train").glob("*.png")) and (data / "val").is_dir():
        print(f"{data.name}: learning from train/ (normal), scoring val/ (anomalous).")
        normal_dir, normal_test_dir, abnormal_dir = "train", None, "val"
    else:
        raise SystemExit(f"{data} has neither train/good nor a flat train/ of photos.")

    dm_cfg = cfg.get("data", {})
    datamodule = Folder(
        name=data.name,
        root=data,
        normal_dir=normal_dir,
        normal_test_dir=normal_test_dir,
        abnormal_dir=abnormal_dir,
        test_split_mode="from_dir",
        val_split_mode="same_as_test",  # threshold is set on our val = Anomalib "test"
        train_batch_size=int(dm_cfg.get("train_batch_size", 16)),
        eval_batch_size=int(dm_cfg.get("eval_batch_size", 16)),
        num_workers=int(dm_cfg.get("num_workers", 0)),  # 0 is safest on macOS
        seed=int(dm_cfg.get("seed", 0)),
    )

    model = build_model(m)
    trainer_kw = dict(cfg.get("trainer") or {})  # e.g. max_epochs, accelerator
    engine = Engine(default_root_dir=str(run / "lightning"), logger=False, **trainer_kw)
    engine.fit(model=model, datamodule=datamodule)
    results = engine.test(model=model, datamodule=datamodule)

    ckpt = engine.trainer.checkpoint_callback.best_model_path if engine.trainer.checkpoint_callback else ""
    if not ckpt:
        ckpt = str(run / "lightning" / "last.ckpt")
        engine.trainer.save_checkpoint(ckpt)
    shutil.copy(ckpt, run / "model.ckpt")

    save_yaml({"model": m, "trainer": trainer_kw, "data": {**dm_cfg, "root": str(data)},
               "config_file": args.config}, run / "config.yaml")
    shutil.copy(data / "crop_config.yaml", run / "crop_config.yaml") if (data / "crop_config.yaml").exists() else None
    metrics = {k: float(v) for k, v in (results[0] if results else {}).items()}
    metrics["threshold_normalised"] = 0.5  # Anomalib post-processor: score>=0.5 => defect
    save_json(metrics, run / "val_metrics.json")
    print("VAL metrics:", metrics)
    print("run folder:", run)


if __name__ == "__main__":
    main()
