"""Shared paths, method configs, run folders, bench records, boxes, and scoring."""
from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
CAMERAS = ("inspection", "top", "wrist")
DATASETS = {
    "few_shot": ROOT / "train" / "data" / "detection" / "few_shot",
    "labeled": ROOT / "train" / "data" / "detection" / "labeled",
    "to_label": ROOT / "train" / "data" / "detection" / "to_label",
}
PHOTOS = DATASETS["few_shot"]
BENCH = PHOTOS / "inspection"
INDEX = BENCH / "index.csv"
LABELS = ROOT / "data" / "labels"
RUNS = ROOT / "results" / "runs"
CONFIGS = ROOT / "configs" / "methods"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
METHOD_FILES = {
    "m1": "m1_text.yaml",
    "m2": "m2_visual.yaml",
    "m3": "m3_visual.yaml",
    "m5": "m5_finetune.yaml",
}
YOLOE = {
    "s": PROJECT / "weights" / "yoloe-26s-seg.pt",
    "m": PROJECT / "weights" / "yoloe-26m-seg.pt",
    "l": PROJECT / "weights" / "yoloe-26l-seg.pt",
}
# n_examples is written as n in the run folder: model-m_n-5.
_NAME_SHORT = {"n_examples": "n"}
VIEWS = ("up_face", "up_corner", "on_side", "down")


# ---------- files and configs

def load_yaml(path: Path) -> dict:
    with Path(path).open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must be a mapping")
    return data


def save_yaml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def model_path(name: str) -> Path:
    """'s', 'm' or 'l' means the matching YOLOE file; anything else is a path."""
    key = str(name).lower()
    if key in YOLOE:
        return YOLOE[key]
    path = Path(name)
    return path if path.is_absolute() else ROOT / path


def use_camera(camera: str, dataset: str | None = None) -> Path:
    """Point records() and scoring at train/data/detection/<dataset>/<camera>."""
    global BENCH, INDEX, PHOTOS
    if dataset:
        if dataset not in DATASETS:
            raise SystemExit(f"Unknown dataset {dataset!r}. Use one of: {', '.join(DATASETS)}.")
        PHOTOS = DATASETS[dataset]
    name = str(camera or "inspection")
    if name not in CAMERAS:
        raise SystemExit(f"Unknown camera {camera!r}. Use one of: {', '.join(CAMERAS)}.")
    BENCH = PHOTOS / name
    INDEX = BENCH / "index.csv"
    if not (BENCH / "train").is_dir():
        raise SystemExit(f"No train photos for {name}: {BENCH / 'train'}")
    return BENCH


def current_bench() -> Path:
    return BENCH


def method_runs(method: str, camera: str = "inspection") -> Path:
    """results/runs/<camera>/<method>/."""
    name = str(camera or "inspection")
    if name not in CAMERAS:
        raise SystemExit(f"Unknown camera {name!r}. Use one of: {', '.join(CAMERAS)}.")
    return RUNS / name / method.lower()


def method_file(method: str) -> Path:
    key = method.lower()
    if key not in METHOD_FILES:
        raise SystemExit(f"Unknown method {method!r}. Use one of: {', '.join(METHOD_FILES)}.")
    return CONFIGS / METHOD_FILES[key]


def load_method_config(method: str, overrides: dict | None = None) -> dict:
    """Base settings for one method, with --set values applied.

    The sweep section is not included. Callers that pass --sweep read it
    from the method file and lay it over this dict.
    """
    spec = load_yaml(method_file(method))
    base = spec.get("base") or {}
    if not isinstance(base, dict):
        raise ValueError(f"{method_file(method)} base must be a mapping")
    config = dict(base)
    config["method"] = method.lower()
    for key, value in (overrides or {}).items():
        config[key] = value
    return config


def _slug(value) -> str:
    if isinstance(value, bool):
        text = "true" if value else "false"
    elif isinstance(value, (list, tuple)):
        text = "+".join(_slug(item) for item in value)
    else:
        text = str(value).strip()
    slug = "".join(ch if ch.isalnum() or ch in "-._+" else "-" for ch in text).strip("-")
    return slug or "x"


def new_run_dir(method: str, config: dict) -> Path:
    """Create results/runs/<camera>/<method>/<date>_<time>_<name_keys>/ and return it.

    name_keys are read from the method file. Each key present in config is
    appended as key-value. A second run in the same minute gets a _2 suffix.
    """
    spec = load_yaml(method_file(method))
    parts = [datetime.now().strftime("%Y-%m-%d_%H%M")]
    for key in spec.get("name_keys") or []:
        if key not in config:
            continue
        parts.append(f"{_NAME_SHORT.get(key, key)}-{_slug(config[key])}")
    name = "_".join(parts)
    folder = method_runs(method, str(config.get("camera") or "inspection"))
    path = folder / name
    index = 2
    while path.exists():
        path = folder / f"{name}_{index}"
        index += 1
    path.mkdir(parents=True)
    return path


# ---------- bench photos and labels

def condition_letter(condition: str) -> str:
    """'C_light' -> 'C'. Anything that is not A-F becomes 'other'."""
    letter = (condition or "?").strip()[:1].upper()
    return letter if letter in "ABCDEF" else "other"


def view_of(name: str) -> str:
    """Orientation from the file name; used only when index.csv has no 'view' column."""
    for view in VIEWS:
        if f"_{view}_" in name:
            return view
    return ""


def camera_of(image: Path, camera: str = "") -> str:
    """Which camera drew this photo, from the argument, the path, or the file name."""
    if camera:
        return camera
    text = f"/{image.as_posix()}/"
    for name in CAMERAS:
        if f"/{name}/" in text or f"_{name}_" in image.name:
            return name
    return "inspection"


def label_file(image: Path, camera: str = "") -> Path:
    """Box file in <split>/labels/, or beside the photo."""
    in_folder = image.parent / "labels" / f"{image.stem}.txt"
    if in_folder.is_file() or (image.parent / "labels").is_dir():
        return in_folder
    beside = image.with_suffix(".txt")
    if beside.is_file() or PHOTOS in image.parents:
        return beside
    return LABELS / camera_of(image, camera) / f"{image.stem}.txt"


def read_yolo(path: Path) -> list[list[float]]:
    """YOLO boxes as cx, cy, w, h, all in 0..1. A missing or empty file means no brick."""
    if not path.is_file() or path.stat().st_size == 0:
        return []
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 5:
            boxes.append([float(part) for part in parts[1:5]])
    return boxes


def load_index() -> list[dict]:
    if not INDEX.is_file():
        return []
    with INDEX.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def records(split: str) -> list[dict]:
    """Photos in <camera>/<split>/. A .txt beside the photo is its boxes."""
    folder = BENCH / split
    if not folder.is_dir():
        raise SystemExit(f"No {split} folder: {folder}")
    photos = sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not photos:
        raise SystemExit(f"No photos in {folder}")
    rows = []
    for image in photos:
        label = label_file(image)
        rows.append({
            "file": f"{split}/{image.name}",
            "image": image,
            "label": label,
            "labelled": label.is_file() and label.stat().st_size > 0,
            "boxes": read_yolo(label) if label.is_file() else [],
            "view": view_of(image.name),
            "letter": "other",
            "camera": camera_of(image),
        })
    return rows


# ---------- boxes

def to_xyxy(box: list[float], width: float = 1.0, height: float = 1.0) -> list[float]:
    """cx, cy, w, h -> x1, y1, x2, y2. Give width and height to get pixels."""
    cx, cy, bw, bh = box
    return [(cx - bw / 2) * width, (cy - bh / 2) * height, (cx + bw / 2) * width, (cy + bh / 2) * height]


def yolo_to_xyxy(box: list[float], width: int, height: int) -> list[float]:
    """Pixel corners of a YOLO box (kept for methods/examples.py)."""
    return to_xyxy(box, width, height)


def iou(a: list[float], b: list[float]) -> float:
    """Overlap of two x1, y1, x2, y2 boxes: 0 = apart, 1 = identical."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) + max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter
    return inter / union if union else 0.0


# ---------- scoring

def match_boxes(gt: list[list[float]], pred: list[tuple[float, list[float]]], thr: float) -> list[tuple[float, bool, float]]:
    """One photo. Predictions are taken best score first; each claims the unused
    ground-truth box it overlaps most, if that overlap is at least `thr`.
    Returns (score, hit, iou) per prediction."""
    used: set[int] = set()
    out = []
    gt_xy = [to_xyxy(box) for box in gt]
    for score, box in sorted(pred, key=lambda item: item[0], reverse=True):
        pred_xy = to_xyxy(box)
        best_j, best = -1, thr
        for j, truth in enumerate(gt_xy):
            if j in used:
                continue
            value = iou(pred_xy, truth)
            if value >= best:
                best, best_j = value, j
        if best_j >= 0:
            used.add(best_j)
            out.append((float(score), True, best))
        else:
            out.append((float(score), False, 0.0))
    return out


def match_flags(gt: list[list[float]], pred: list[tuple[float, list[float]]], thr: float) -> list[bool]:
    """Hit or miss per prediction, best score first (kept for older callers)."""
    return [hit for _score, hit, _iou in match_boxes(gt, pred, thr)]


def average_precision(ranked_hits: list[bool], n_gt: int) -> float:
    """AP with 101-point interpolation. `ranked_hits` must be sorted by score
    across ALL photos, best first."""
    if n_gt <= 0:
        return 1.0 if not ranked_hits else 0.0
    tp = fp = 0
    recall, precision = [], []
    for hit in ranked_hits:
        tp += hit
        fp += not hit
        recall.append(tp / n_gt)
        precision.append(tp / (tp + fp))
    envelope = precision[:]
    for i in range(len(envelope) - 2, -1, -1):
        envelope[i] = max(envelope[i], envelope[i + 1])
    total = 0.0
    for point in (index / 100 for index in range(101)):
        height = 0.0
        for rec, prec in zip(recall, envelope):
            if rec >= point:
                height = max(height, prec)
        total += height
    return total / 101


def score_group(images: list[dict], thr: float = 0.5, score_thr: float | None = None) -> dict:
    """images: dicts with 'gt' (boxes) and 'pred' (list of (score, box)).

    AP50 uses every predicted box, ranked by score across all photos.
    Precision, recall, F1, mean IoU and the exactly-one rate use only boxes with
    score >= score_thr (all boxes when score_thr is None): the boxes the station
    would actually act on."""
    pairs: list[tuple[float, bool]] = []
    n_gt = tp = fp = fn = 0
    ious: list[float] = []
    single = single_ok = 0
    for image in images:
        gt = image["gt"]
        matched = match_boxes(gt, image["pred"], thr)
        pairs.extend((score, hit) for score, hit, _ in matched)
        kept = [m for m in matched if score_thr is None or m[0] >= score_thr]
        hits = sum(hit for _, hit, _ in kept)
        n_gt += len(gt)
        tp += hits
        fp += len(kept) - hits
        fn += len(gt) - hits
        ious.extend(value for _, hit, value in kept if hit)
        if len(gt) == 1:
            single += 1
            single_ok += len(kept) == 1 and kept[0][1]
    pairs.sort(key=lambda item: item[0], reverse=True)
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "images": len(images),
        "gt": n_gt,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "ap50": round(average_precision([hit for _, hit in pairs], n_gt), 4),
        "mean_iou": round(sum(ious) / len(ious), 4) if ious else None,
        "exactly_one": round(single_ok / single, 4) if single else None,
        "single_brick_photos": single,
    }


def percentile(values: list[float], fraction: float) -> float | None:
    """Linear-interpolated percentile, e.g. 0.5 = median, 0.95 = slowest 5%."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)