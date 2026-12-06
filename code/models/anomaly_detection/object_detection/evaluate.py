"""Score a prediction file against the hand-drawn boxes. No model is loaded.

    .venv/bin/python detection/evaluate.py --run results/runs/inspection/m3/<run>/val
    .venv/bin/python detection/evaluate.py --run results/runs/inspection/m3/<run>

score_run(folder) writes folder/metrics.json from folder/predictions.jsonl.
Passing a run folder re-scores its val/ and test/ when those exist.
A photo with no label file is counted as unlabelled and is not scored. An empty
label file means the photo has no brick. Boxes match at IoU 0.5. Latency uses
every image after the warmup flag.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import RUNS, condition_letter, current_bench, label_file, load_index, load_yaml, percentile, read_yolo, score_group, use_camera, write_json


def labelled_cases(run: Path) -> tuple[list[dict], int]:
    cases = []
    unlabelled = 0
    with (run / "predictions.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            image = current_bench() / row["file"]
            label = label_file(image)
            if not label.is_file():
                unlabelled += 1
                continue
            pred = list(zip(row.get("scores") or [], row.get("boxes") or []))
            cases.append({
                "file": row["file"],
                "gt": read_yolo(label),
                "pred": pred,
                "latency_ms": row.get("latency_ms"),
                "warmup": bool(row.get("warmup")),
            })
    letters = {item["file"]: condition_letter(item.get("condition", "")) for item in load_index()}
    for case in cases:
        case["letter"] = letters.get(case["file"], "other")
    return cases, unlabelled


def metrics_of(cases: list[dict], unlabelled: int) -> dict:
    def pack(group: list[dict]) -> dict:
        return score_group([{"gt": item["gt"], "pred": item["pred"]} for item in group])

    by_letter = {}
    for letter in "ABCDEF":
        group = [item for item in cases if item["letter"] == letter]
        if group:
            by_letter[letter] = pack(group)
    timed = [item["latency_ms"] for item in cases if not item["warmup"] and item["latency_ms"] is not None]
    return {
        "overall": pack(cases),
        "by_condition": by_letter,
        "unlabelled": unlabelled,
        "latency_ms": {
            "n": len(timed),
            "median": None if not timed else round(percentile(timed, 0.5), 3),
            "p95": None if not timed else round(percentile(timed, 0.95), 3),
        },
    }


def camera_of_run(folder: Path) -> str:
    """The camera stored with the run. Older inspection runs have no camera key."""
    folder = Path(folder)
    for candidate in (folder, folder.parent):
        path = candidate / "config.yaml"
        if path.is_file():
            return str(load_yaml(path).get("camera") or "inspection")
    return "inspection"


def detection_counts(folder: Path) -> dict:
    """How many boxes the model drew, whether or not a photo is labelled."""
    images = boxes = with_box = 0
    timed = []
    with (folder / "predictions.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            count = len(row.get("boxes") or [])
            images += 1
            boxes += count
            with_box += bool(count)
            if not row.get("warmup") and row.get("latency_ms") is not None:
                timed.append(row["latency_ms"])
    return {
        "images": images,
        "with_box": with_box,
        "boxes": boxes,
        "latency_ms": None if not timed else round(percentile(timed, 0.5), 3),
    }


def score_run(folder: Path) -> dict:
    """Score folder/predictions.jsonl and write folder/metrics.json."""
    folder = Path(folder)
    config_path = folder / "config.yaml"
    if not config_path.is_file():
        config_path = folder.parent / "config.yaml"
    saved = load_yaml(config_path) if config_path.is_file() else {}
    use_camera(str(saved.get("camera") or camera_of_run(folder)), saved.get("dataset") or "few_shot")
    if not (folder / "predictions.jsonl").is_file():
        raise SystemExit(f"No predictions.jsonl in {folder}")
    cases, unlabelled = labelled_cases(folder)
    report = metrics_of(cases, unlabelled)
    report["detections"] = detection_counts(folder)
    write_json(folder / "metrics.json", report)
    return report


def print_report(folder: Path, report: dict) -> None:
    try:
        label = folder.resolve().relative_to(RUNS.resolve())
    except ValueError:
        label = folder
    overall = report["overall"]
    found = report.get("detections") or {}
    if report["unlabelled"] and not overall["images"]:
        print(
            f"{label}: {found.get('images', 0)} photos, {found.get('boxes', 0)} boxes, "
            f"{report['unlabelled']} not labelled yet. F1 waits until a .txt sits beside each photo."
        )
    else:
        print(
            f"{label}: F1 {overall['f1']}  P {overall['precision']}  R {overall['recall']}  "
            f"AP50 {overall['ap50']}  images {overall['images']}  unlabelled {report['unlabelled']}"
        )
    latency = report["latency_ms"]
    if latency["n"]:
        print(f"  latency after warmup: median {latency['median']} ms, p95 {latency['p95']} ms")


def folders_of(path: Path) -> list[Path]:
    if (path / "predictions.jsonl").is_file():
        return [path]
    found = [folder for folder in (path / "val", path / "test") if (folder / "predictions.jsonl").is_file()]
    if not found:
        raise SystemExit(f"No predictions.jsonl in {path}")
    return found


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Score one prediction folder")
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args(argv)
    for folder in folders_of(args.run):
        print_report(folder, score_run(folder))


if __name__ == "__main__":
    main()
