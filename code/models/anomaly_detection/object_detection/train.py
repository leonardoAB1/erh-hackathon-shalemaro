"""Fit a method on train, score it on val, and keep the best settings.

    .venv/bin/python hackathon/detection/train.py --method m1 --camera inspection
    .venv/bin/python hackathon/detection/train.py --method m1 --camera top
    .venv/bin/python hackathon/detection/train.py --method m1 --camera wrist

Without --sweep the base settings are used (plus any --set). With --sweep every
combination in the method file is tried on val. The best val F1 is kept, and a
tie goes to the faster run. Each scored setting is appended to
results/runs/<camera>/sweep.csv. That file is val only. The test split is never read.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (
    CAMERAS, DATASETS, RUNS, load_method_config, load_yaml, method_file, method_runs,
    new_run_dir, records, save_yaml, use_camera,
)

LEAD = ["run", "candidate", "kept"]
METRICS = [
    "images", "gt", "tp", "fp", "fn",
    "precision", "recall", "f1", "ap50", "mean_iou", "exactly_one", "single_brick_photos",
    "unlabelled", "latency_n", "latency_ms", "latency_p95",
]
from evaluate import score_run
from methods import get
from predict_lib import predict


def parse_set(items: list[str]) -> dict:
    overrides = {}
    for item in items:
        key, sep, raw = item.partition("=")
        if not sep or not key:
            raise SystemExit(f"--set expects key=value, got {item!r}")
        overrides[key] = yaml.safe_load(raw)
    return overrides


def expand_sweep(base: dict, sweep) -> list[dict]:
    """One config per sweep row. A mapping is the product of its lists; a list is those rows."""
    if not sweep:
        return [dict(base)]
    if isinstance(sweep, list):
        if not sweep:
            raise SystemExit("The sweep is empty.")
        return [{**base, **row} for row in sweep]
    if not isinstance(sweep, dict):
        raise SystemExit("sweep must be a mapping of lists or a list of rows.")
    keys = list(sweep)
    axes = []
    for key in keys:
        value = sweep[key]
        axis = list(value) if isinstance(value, list) else [value]
        if not axis:
            raise SystemExit(f"sweep.{key} is empty.")
        axes.append(axis)
    return [{**base, **dict(zip(keys, picked))} for picked in itertools.product(*axes)]


def sweep_columns(sweep) -> list[str]:
    if isinstance(sweep, dict):
        return list(sweep)
    if isinstance(sweep, list):
        columns = []
        for row in sweep:
            for key in row:
                if key not in columns:
                    columns.append(key)
        return columns
    return []


def cell(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, dict)):
        return json.dumps(value, separators=(",", ":"))
    if value is None:
        return ""
    return value


def update_sweep(camera: str, new_rows: list[dict]) -> Path:
    """Append val rows to results/runs/<camera>/sweep.csv.

    One file per camera, shared by m1, m2, m3, and m5. Older rows stay.
    A new config key becomes a new column. Test results are not written here.
    """
    path = RUNS / camera / "sweep.csv"
    old = []
    if path.is_file():
        with path.open(newline="", encoding="utf-8") as handle:
            old = list(csv.DictReader(handle))
    rows = old + [{key: cell(value) for key, value in row.items()} for row in new_rows]
    return write_sweep(camera, rows)


def write_sweep(camera: str, rows: list[dict]) -> Path:
    seen = []
    for row in rows:
        for key in row:
            if key not in LEAD and key not in METRICS and key not in seen:
                seen.append(key)
    front = [key for key in ("method", "camera") if key in seen]
    config_keys = front + [key for key in seen if key not in front]
    fields = [*LEAD, *config_keys, *METRICS]
    path = RUNS / camera / "sweep.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})
    return path


def run_candidate(config: dict, folder: Path, train_rows: list[dict], val_rows: list[dict]) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    get(config["method"]).fit(train_rows, val_rows, config, folder)
    save_yaml(folder / "config.yaml", config)
    predict(folder, "train", folder / "train")
    predict(folder, "val", folder / "val")
    return score_run(folder / "val")


def row_of(index: int, config: dict, report: dict) -> dict:
    """One val attempt: the resolved config plus every overall number we score."""
    latency = report["latency_ms"]
    row = {"candidate": f"{index:03d}", "kept": False}
    row.update(config)
    row.update(report["overall"])
    row["unlabelled"] = report["unlabelled"]
    row["latency_n"] = latency["n"]
    row["latency_ms"] = latency["median"]
    row["latency_p95"] = latency["p95"]
    return row


def _latency(row: dict) -> float:
    value = row.get("latency_ms")
    return 0.0 if value in (None, "") else float(value)


def better(row: dict, best: dict | None) -> bool:
    if best is None or row["f1"] > best["f1"]:
        return True
    return row["f1"] == best["f1"] and _latency(row) < _latency(best)


def promote(winner: Path, run: Path) -> None:
    shutil.copytree(winner / "artefact", run / "artefact")
    shutil.copytree(winner / "val", run / "val")
    shutil.copy2(winner / "config.yaml", run / "config.yaml")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Fit one method and validate it")
    parser.add_argument("--method", required=True, choices=("m1", "m2", "m3", "m5"))
    parser.add_argument("--camera", default="inspection", choices=CAMERAS)
    parser.add_argument("--data", default="few_shot", choices=tuple(DATASETS))
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    parser.add_argument("--sweep", action="store_true", help="try the sweep section on val and keep the best")
    args = parser.parse_args(argv)

    bench = use_camera(args.camera, args.data)
    base = load_method_config(args.method, parse_set(args.set))
    base["camera"] = args.camera
    base["dataset"] = args.data
    spec = load_yaml(method_file(args.method))
    if args.sweep:
        columns = sweep_columns(spec.get("sweep"))
        configs = expand_sweep(base, spec.get("sweep"))
        if not spec.get("sweep"):
            print("No sweep section; using the base settings.")
    else:
        columns = []
        configs = [base]
    if not configs:
        raise SystemExit("Nothing to train.")

    train_rows, val_rows = records("train"), records("val")
    print(f"{args.method} on {args.camera}: {len(train_rows)} train, {len(val_rows)} val  ({bench})")
    print(f"{len(configs)} setting(s)")

    if len(configs) == 1:
        run = new_run_dir(args.method, configs[0])
        report = run_candidate(configs[0], run, train_rows, val_rows)
        row = row_of(0, configs[0], report)
        row["run"] = run.name
        row["kept"] = True
        sweep = update_sweep(args.camera, [row])
        found = report.get("detections") or {}
        overall = report["overall"]
        if report.get("unlabelled") and not overall["images"]:
            print(
                f"Kept {run}  {found.get('images', 0)} val photos, "
                f"{found.get('boxes', 0)} boxes. No drawn boxes yet, so no F1."
            )
        else:
            print(f"Kept {run}  val F1 {overall['f1']}  AP50 {overall['ap50']}")
        print(f"Sweep {sweep}")
        return

    work = method_runs(args.method, args.camera) / f".partial_{datetime.now().strftime('%Y-%m-%d_%H%M%S')}"
    work.mkdir(parents=True, exist_ok=True)
    rows = []
    best_row = None
    best_index = 0
    try:
        for index, config in enumerate(configs):
            shown = {key: config[key] for key in columns if key in config}
            print(f"[{index + 1}/{len(configs)}] {shown}")
            report = run_candidate(config, work / f"{index:03d}", train_rows, val_rows)
            row = row_of(index, config, report)
            rows.append(row)
            print(f"    val F1 {row['f1']}  AP50 {row['ap50']}  latency {row['latency_ms']} ms")
            if better(row, best_row):
                best_row = row
                best_index = index
        run = new_run_dir(args.method, configs[best_index])
        promote(work / f"{best_index:03d}", run)
        for index, row in enumerate(rows):
            row["run"] = run.name
            row["kept"] = index == best_index
        sweep = update_sweep(args.camera, rows)
        shutil.move(str(work), str(run / "candidates"))
    except (Exception, SystemExit):
        print(f"Stopped. Partial results are in {work}")
        raise
    print(f"Kept {run}  val F1 {best_row['f1']}  AP50 {best_row['ap50']}")
    print(f"Sweep {sweep}")


if __name__ == "__main__":
    main()
