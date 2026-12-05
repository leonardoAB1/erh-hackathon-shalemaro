"""Latency of the Anomalib IR per device and precision, into model cards.

For every exported IR (camera, model, brick, precision) and every device
asked for that OpenVINO sees, it compiles the model with a static batch of
one, runs ``--warmup`` untimed and ``--runs`` timed inferences, and:

- appends one ``steps.csv`` row per timed run through ``bench.timing``
- writes or updates ``model.json`` next to the IR: data, metrics from the
  dataset's ``results.csv``, and one latency entry per device with its
  precision and input size. The card's ``device`` is the fastest one

Needs only ``openvino`` (Studio's venv or ``~/anomalib-env``). From
``code/`` on the station::

    PYTHONPATH=. ~/anomalib-env/bin/python -m shalemaro.detect.bench \\
        --models ~/shalemaro-data/models/anomalib --camera inspect \\
        --results ~/shalemaro-data/lego-t1-dataset/results.csv \\
        --dataset ~/shalemaro-data/lego-t1-dataset

``--dataset`` also scores the test crops on every device and precision and
puts the F1 in the latency entry, so a precision that loses accuracy shows.
"""

import argparse
import csv
import json
import platform
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from shalemaro.bench.timing import step
from shalemaro.detect.external import EXTERNAL_DIR
from shalemaro.detect.layout import (
    BIN_FILE,
    CARD_FILE,
    DEFAULT_MODEL,
    METADATA_FILE,
    MODEL_FOLDERS,
    PRECISIONS,
    XML_FILE,
    camera_folder,
    exported_bricks,
    folder_from_brick,
    ir_dir,
    model_folder,
)
from shalemaro.detect.result import BAD

DEFAULT_RUNS = 50
DEFAULT_WARMUP = 5
DEFAULT_DEVICES = ("CPU", "GPU", "NPU")
MS_PER_S = 1e3
P50 = 50
P95 = 95
DECIMALS = 3
RANDOM_SEED = 0
HALF = 0.5
DATASET_NAME = "shalemaro-erh/shalemaro-data lego-t1-dataset"
GOOD_SPLIT = "test/good"
DEFECT_SPLIT = "test/defect_fake"
CPU_INFO = Path("/proc/cpuinfo")


def latency_stats(samples_ms: list[float]) -> dict[str, float | int]:
    values = np.asarray(samples_ms, dtype=np.float64)
    return {
        "runs": int(values.size),
        "mean_ms": round(float(values.mean()), DECIMALS),
        "p50_ms": round(float(np.percentile(values, P50)), DECIMALS),
        "p95_ms": round(float(np.percentile(values, P95)), DECIMALS),
        "min_ms": round(float(values.min()), DECIMALS),
        "max_ms": round(float(values.max()), DECIMALS),
    }


def results_metrics(
    results_csv: Path | None, camera: str, model: str, brick: str
) -> dict[str, float]:
    """AUROC, F1 and fit time of the run, from the dataset's results.csv."""
    if results_csv is None or not Path(results_csv).is_file():
        return {}
    with Path(results_csv).open(newline="") as handle:
        for row in csv.DictReader(handle):
            if (
                row.get("camera") == camera_folder(camera)
                and row.get("brick") == folder_from_brick(brick)
                and row.get("model") == model
            ):
                return {
                    key: float(row[key])
                    for key in ("image_AUROC", "image_F1", "fit_s")
                    if row.get(key)
                }
    return {}


def f1_score(labels: list[bool], predictions: list[bool]) -> float:
    true_pos = sum(p and t for p, t in zip(predictions, labels, strict=True))
    false_pos = sum(
        p and not t for p, t in zip(predictions, labels, strict=True)
    )
    false_neg = sum(
        t and not p for p, t in zip(predictions, labels, strict=True)
    )
    denominator = 2 * true_pos + false_pos + false_neg
    return 2 * true_pos / denominator if denominator else 0.0


def card_key(entry: dict) -> tuple:
    return (entry["device"], entry["precision"], tuple(entry["input_size"]))


def update_card(
    card: dict,
    *,
    camera: str,
    model: str,
    brick: str,
    precision: str,
    input_size: tuple[int, int],
    metrics: dict[str, float],
    latency: dict,
) -> dict:
    """The card with this latency entry added or replaced; the fastest
    device becomes the card's ``device``."""
    entries = [
        e for e in card.get("latency", []) if card_key(e) != card_key(latency)
    ]
    entries.append(latency)
    entries.sort(key=lambda e: e["p50_ms"])
    fastest = entries[0]
    updated = {
        **card,
        "name": f"anomalib-{model}-{camera}-{brick}-{precision}",
        "task": "good or bad brick from one crop (anomaly detection)",
        "model": model,
        "camera": camera,
        "brick": brick,
        "precision": precision,
        "input_size": list(input_size),
        "files": {"xml": XML_FILE, "bin": BIN_FILE, "metadata": METADATA_FILE},
        "data": {
            "dataset": DATASET_NAME,
            "train": (
                f"{camera_folder(camera)}/{folder_from_brick(brick)}/train/good"
            ),
            "defects": "synthetic (defect_fake)",
        },
        "metrics": {**card.get("metrics", {}), **metrics},
        "device": fastest["device"],
        "latency_ms": fastest["p50_ms"],
        "latency": entries,
        "updated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    return updated


def write_card(path: Path, card: dict) -> None:
    path.write_text(json.dumps(card, indent=2) + "\n", newline="\n")


def read_card(path: Path) -> dict:
    return json.loads(path.read_text()) if path.is_file() else {}


def cpu_name() -> str:
    if CPU_INFO.is_file():
        for line in CPU_INFO.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def device_name(core: Any, device: str) -> str:
    try:
        return str(core.get_property(device, "FULL_DEVICE_NAME"))
    except RuntimeError:
        return device


def static_model(core: Any, xml: Path, input_hw: tuple[int, int]) -> Any:
    model = core.read_model(str(xml))
    name = model.inputs[0].get_any_name()
    model.reshape({name: [1, 3, *input_hw]})
    return model


def time_ir(
    core: Any,
    xml: Path,
    device: str,
    input_hw: tuple[int, int],
    runs: int,
    warmup: int,
    step_model: str,
    precision: str,
    steps_dir: Path | None = None,
) -> dict:
    """Compile time and latency statistics of one IR on one device."""
    model = static_model(core, xml, input_hw)
    start = time.perf_counter()
    compiled = core.compile_model(model, device)
    compile_s = time.perf_counter() - start
    rng = np.random.default_rng(RANDOM_SEED)
    tensor = rng.random((1, 3, *input_hw), dtype=np.float32)
    for _ in range(warmup):
        compiled(tensor)
    samples = []
    for _ in range(runs):
        with step(step_model, device, precision, out_dir=steps_dir):
            began = time.perf_counter()
            compiled(tensor)
            samples.append((time.perf_counter() - began) * MS_PER_S)
    return {
        **latency_stats(samples),
        "compile_s": round(compile_s, DECIMALS),
    }


def auroc(labels: list[bool], scores: list[float]) -> float | None:
    """Area under the ROC curve (bad = positive); None without both."""
    positives = [s for s, bad in zip(scores, labels, strict=True) if bad]
    negatives = [s for s, bad in zip(scores, labels, strict=True) if not bad]
    if not positives or not negatives:
        return None
    pos = np.asarray(positives)[:, None]
    neg = np.asarray(negatives)[None, :]
    wins = (pos > neg).sum() + HALF * (pos == neg).sum()
    return float(wins / (pos.size * neg.size))


def score_key(prefix: str, key: str) -> str:
    return f"{prefix}_{key}" if prefix else key


def score_dataset(
    detector: Any,
    dataset_dir: Path,
    brick: str,
    defect_split: str = DEFECT_SPLIT,
    prefix: str = "",
) -> dict:
    """F1, accuracy and AUROC of the detector on the brick's test crops.

    ``prefix`` names the source in the keys (``quadcore_test_F1``) so an
    external dataset never overwrites the numbers from our own.
    """
    import cv2

    root = (
        Path(dataset_dir)
        / camera_folder(detector.camera)
        / folder_from_brick(brick)
    )
    labels: list[bool] = []
    predictions: list[bool] = []
    scores: list[float] = []
    for split, is_bad in ((GOOD_SPLIT, False), (defect_split, True)):
        for path in sorted((root / split).glob("*.png")):
            result = detector.infer(cv2.imread(str(path)), brick)
            labels.append(is_bad)
            predictions.append(result.label == BAD)
            scores.append(float(result.score))
    if not labels:
        return {}
    correct = sum(p == t for p, t in zip(predictions, labels, strict=True))
    out = {
        "test_images": len(labels),
        "test_defects": sum(labels),
        "test_F1": round(f1_score(labels, predictions), DECIMALS),
        "test_accuracy": round(correct / len(labels), DECIMALS),
    }
    area = auroc(labels, scores)
    if area is not None:
        out["test_AUROC"] = round(area, DECIMALS)
    return {score_key(prefix, k): v for k, v in out.items()}


def bench(
    models_dir: Path,
    camera: str,
    model: str,
    bricks: list[str] | None,
    precisions: list[str],
    devices: list[str],
    runs: int,
    warmup: int,
    results_csv: Path | None = None,
    dataset_dir: Path | None = None,
    steps_dir: Path | None = None,
    defect_split: str = DEFECT_SPLIT,
    score_prefix: str = "",
) -> list[dict]:
    import openvino as ov

    from shalemaro.detect.anomalib_ov import OpenVinoDetector

    if steps_dir is not None:
        steps_dir.mkdir(parents=True, exist_ok=True)
    core = ov.Core()
    available = core.available_devices
    usable = [d for d in devices if d in available]
    skipped = sorted(set(devices) - set(usable))
    if skipped:
        print(f"not on this machine: {skipped}; available: {available}")
    rows = []
    for precision in precisions:
        found = exported_bricks(models_dir, camera, model, precision)
        for brick in bricks or found:
            if brick not in found:
                print(f"no {precision} IR for {brick}, skipped")
                continue
            folder = ir_dir(models_dir, camera, model, brick, precision)
            metadata = read_card(folder / METADATA_FILE)
            input_hw = tuple(metadata.get("input_size", (256, 256)))
            card = read_card(folder / CARD_FILE)
            for device in usable:
                try:
                    timing = time_ir(
                        core,
                        folder / XML_FILE,
                        device,
                        input_hw,
                        runs,
                        warmup,
                        f"anomalib-{model}",
                        precision,
                        steps_dir,
                    )
                except RuntimeError as error:
                    first_line = str(error).strip().splitlines()[-1]
                    print(f"{brick} {device} {precision} failed: {first_line}")
                    continue
                entry = {
                    "device": device,
                    "device_name": device_name(core, device),
                    "precision": precision,
                    "input_size": list(input_hw),
                    "batch": 1,
                    "warmup": warmup,
                    **timing,
                    "host": platform.node(),
                    "cpu": cpu_name(),
                    "openvino": ov.get_version(),
                    "measured_utc": datetime.now(UTC).isoformat(
                        timespec="seconds"
                    ),
                }
                if dataset_dir is not None:
                    detector = OpenVinoDetector(
                        models_dir,
                        camera=camera,
                        device=device,
                        precision=precision,
                        model=model,
                        core=core,
                    )
                    entry.update(
                        score_dataset(
                            detector,
                            dataset_dir,
                            brick,
                            defect_split,
                            score_prefix,
                        )
                    )
                card = update_card(
                    card,
                    camera=camera,
                    model=model,
                    brick=brick,
                    precision=precision,
                    input_size=input_hw,
                    metrics=results_metrics(results_csv, camera, model, brick),
                    latency=entry,
                )
                write_card(folder / CARD_FILE, card)
                row = {"brick": brick, **entry}
                rows.append(row)
                print(
                    f"{brick:15s} {device:4s} {precision:5s} "
                    f"{input_hw[0]}x{input_hw[1]} p50 {entry['p50_ms']} ms "
                    f"p95 {entry['p95_ms']} ms compile {entry['compile_s']} s"
                    + (
                        f" F1 {entry[f1_key]}"
                        if (f1_key := score_key(score_prefix, "test_F1"))
                        in entry
                        else ""
                    ),
                    flush=True,
                )
    return rows


def check_score_source(
    dataset_dir: Path | None, defect_split: str, source: str
) -> None:
    """Scores from anything but our own fake defects need a source name,
    so they never overwrite our numbers in the card."""
    if dataset_dir is None or source:
        return
    external = EXTERNAL_DIR in Path(dataset_dir).parts
    if external or defect_split != DEFECT_SPLIT:
        raise SystemExit(
            "scoring an external dataset or another defect split: "
            "name it with --source (e.g. --source quadcore)"
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--camera", default="inspect")
    parser.add_argument(
        "--model", default=DEFAULT_MODEL, choices=sorted(MODEL_FOLDERS)
    )
    parser.add_argument("--bricks", nargs="*")
    parser.add_argument("--precisions", nargs="+", default=list(PRECISIONS))
    parser.add_argument("--devices", nargs="+", default=list(DEFAULT_DEVICES))
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--results", type=Path, help="dataset results.csv")
    parser.add_argument(
        "--dataset", type=Path, help="lego-t1-dataset, to score test crops"
    )
    parser.add_argument(
        "--steps-dir", type=Path, help="where steps.csv goes (default monitor)"
    )
    parser.add_argument(
        "--defect-split",
        default=DEFECT_SPLIT,
        help="defect folder to score, e.g. test/defect_real",
    )
    parser.add_argument(
        "--source",
        default="",
        help="source name for an external --dataset; prefixes its scores",
    )
    args = parser.parse_args(argv)
    model_folder(args.model)
    check_score_source(args.dataset, args.defect_split, args.source)
    bench(
        args.models,
        args.camera,
        args.model,
        args.bricks,
        args.precisions,
        args.devices,
        args.runs,
        args.warmup,
        args.results,
        args.dataset,
        args.steps_dir,
        args.defect_split,
        args.source,
    )


if __name__ == "__main__":
    main()
