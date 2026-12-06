"""The hackathon weekend in one JSON: how the station's metrics changed.

    pixi run weekend                     # data root from SHALEMARO_DATA_DIR
    pixi run weekend --root DIR --out weekend.json

Reads what the station already logs under the data root, every source
optional:

- ``monitor/monitor-*.csv`` (``bench/monitor.py``, 1 Hz): power,
  temperatures, CPU, GPU frequency, NPU busy. Downsampled to one-minute
  buckets (min, mean, max), read incrementally so a rebuild only parses the
  rows added since the last one
- ``monitor/cycles.csv``, ``trials*.csv``, ``steps.csv``: closed-loop
  cycles, sort success and latency per device
- ``depth/recording_events.jsonl``: demonstration recording
- ``studio/data/physicalai.db``: training jobs and model names, read only;
  ``studio/logs/jobs/*.log`` when it is missing
- ``studio/logs/inference.log``: policy runs, with backend and device
- ``studio/models/*/version_*/metrics.csv``, ``modal-models/...``: loss
- ``*/results.csv``: Anomalib AUROC per camera, brick and model
- ``modal-models/*`` and ``monitor/modal_apps.json``: cloud training on
  Modal (``bench/modal_runs.py``)

Output: series, phases (recording, training, policy runs, closed loop),
story numbers and a judging scorecard (``bench/scorecard.py``) for the whole
weekend and each local day (``LOCAL_ZONE``, Zurich), training curves,
anomaly results and latency.
Times are UTC epoch seconds. A missing or broken source leaves its section
empty; building never raises on bad data.
"""

import argparse
import csv
import gzip
import json
import re
import sqlite3
import statistics
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from shalemaro.bench.paths import data_dir
from shalemaro.bench.scorecard import score
from shalemaro.bench.summary import p50_p95
from shalemaro.bench.timing import STEPS_FILE
from shalemaro.bench.trials import BAD, GOOD, TRIALS_FILE

SCHEMA = 1
MONITOR = "monitor"
CACHE_FILE = "weekend.json"
MODAL_APPS_FILE = "modal_apps.json"
"""``modal app list --json``, saved by ``bench/modal_runs.py collect``."""
CYCLES_FILE = "cycles.csv"
RECORDING_EVENTS = Path("depth") / "recording_events.jsonl"
STUDIO_DB = Path("studio") / "data" / "physicalai.db"
JOB_LOGS = Path("studio") / "logs" / "jobs"
INFERENCE_LOG = Path("studio") / "logs" / "inference.log"
MODEL_FOLDERS = (Path("studio") / "models", Path("modal-models"))
RESULTS_FILE = "results.csv"
RESULTS_DEPTH = 3

MINUTE_S = 60
HOUR_S = 3600.0
DAY = timedelta(days=1)
LOCAL_ZONE = "Europe/Zurich"
"""Days and their scorecards end at local midnight where the event is."""
WINTER_OFFSET = timedelta(hours=1)
"""Zurich in December, for a system without a time zone database."""


def local_zone() -> tzinfo:
    try:
        return ZoneInfo(LOCAL_ZONE)
    except ZoneInfoNotFoundError:
        return timezone(WINTER_OFFSET, "CET")


J_PER_KWH = 3.6e6
PERCENT = 100.0
TJMAX_C = 100.0
"""Core Ultra parts throttle near 100 C."""
MAX_SAMPLE_GAP_S = 15.0
"""Monitor rows further apart than this are a gap, not integrated."""
RECORDING_MERGE_S = 600.0
"""Recording episodes closer than this show as one session."""
LOOP_MERGE_S = 300.0
"""Cycles closer than this show as one closed-loop run."""
CURVE_POINTS = 120
"""Most points per training curve."""
MIN_REBUILD_S = 60.0
ROUND = 2
SHORT_ID = 8
ACCELERATORS = ("GPU", "NPU")
OPENVINO = "openvino"
DETECT_HINTS = (
    "detect",
    "patchcore",
    "padim",
    "efficient",
    "fastflow",
    "stfpm",
    "dinomaly",
    "anomalib",
    "anomalydino",
)

RECORDING = "recording"
TRAINING = "training"
POLICY = "policy"
LOOP = "loop"
CLOUD = "cloud"
"""Phase kind of a training run on a cloud GPU (Modal)."""

POWER = "power_w"
PLATFORM = "platform_w"
TEMP = "temp_c"
CPU = "cpu_pct"
NPU = "npu_pct"
GPU = "gpu_mhz"
SERIES_KEYS = (POWER, PLATFORM, TEMP, CPU, NPU, GPU)
SUM, COUNT, LOW, HIGH = range(4)
ENERGY = len(SERIES_KEYS)
"""Index of the integrated package energy in a bucket."""

WORKER_START = re.compile(r"Starting worker ModelWorker-([0-9a-f-]+)")
WORKER_STOP = re.compile(r"Stopped worker ModelWorker-([0-9a-f-]+)")
MANIFEST = re.compile(r"backend=(\w+), device=(\w+)")
UUID = re.compile(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}")


def _float(text: Any) -> float | None:
    if text is None or text == "":
        return None
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if value == value else None  # drops NaN


def _epoch(text: str) -> float | None:
    """ISO time to epoch seconds; naive times are UTC."""
    try:
        value = datetime.fromisoformat(text.strip())
    except (AttributeError, ValueError):
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.timestamp()


def _r(value: float | None, digits: int = ROUND) -> float | None:
    return None if value is None else round(value, digits)


def _short(name: str) -> str:
    return name[:SHORT_ID]


def _display(folder: str) -> str:
    """A folder name, shortened when it is a UUID."""
    return _short(folder) if UUID.fullmatch(folder) else folder


def _match_column(header: list[str], key: str) -> int | None:
    """Index of the column behind a series. Names vary between machines,
    so match by prefix like ``hmi/metrics.py`` does."""

    def first(test: Callable[[str], bool]) -> int | None:
        return next((i for i, name in enumerate(header) if test(name)), None)

    if key == POWER:
        return first(lambda n: n.startswith("power_w_package"))
    if key == PLATFORM:
        return first(lambda n: n.startswith("power_w_psys"))
    if key == TEMP:
        found = first(lambda n: n.startswith("temp_c_") and "package" in n)
        return (
            found
            if found is not None
            else first(lambda n: n.startswith("temp_c_coretemp"))
        )
    if key == CPU:
        return first(lambda n: n == "cpu_util_pct")
    if key == NPU:
        return first(lambda n: n.startswith("npu_busy_pct"))
    if key == GPU:
        return first(lambda n: n.startswith("gpu_freq_mhz"))
    return None


# ---------------------------------------------------------------- monitor


@dataclass
class _FileState:
    offset: int = 0
    header: list[str] | None = None
    columns: dict[str, int] = field(default_factory=dict)
    last_t: float | None = None
    size: int = -1


class MonitorBuckets:
    """One-minute buckets of the monitor logs, updated incrementally.

    Each bucket holds, per series, [sum, count, min, max], and the package
    energy integrated from power over that minute.
    """

    def __init__(self) -> None:
        self.files: dict[Path, _FileState] = {}
        self.buckets: dict[int, list[Any]] = {}

    def update(self, folder: Path) -> None:
        paths = sorted(folder.glob("monitor-*.csv")) + sorted(
            folder.glob("monitor-*.csv.gz")
        )
        for path in paths:
            try:
                self._read(path)
            except (OSError, EOFError, UnicodeDecodeError, csv.Error) as e:
                print(f"weekend: skipping {path.name}: {e}")

    def _read(self, path: Path) -> None:
        state = self.files.setdefault(path, _FileState())
        size = path.stat().st_size
        if path.suffix == ".gz":
            if state.size >= 0:
                return  # a rotated archive does not change; read once
            state.size = size
            with gzip.open(path, "rt", newline="") as handle:
                self._rows(state, handle.read().splitlines())
            return
        if size < state.offset:
            return  # replaced or truncated: keep what was read
        if size == state.offset:
            return
        with path.open("rb") as handle:
            handle.seek(state.offset)
            chunk = handle.read(size - state.offset)
        end = chunk.rfind(b"\n")
        if end < 0:
            return
        state.offset += end + 1
        self._rows(state, chunk[: end + 1].decode().splitlines())

    def _rows(self, state: _FileState, lines: list[str]) -> None:
        reader = csv.reader(lines)
        if state.header is None:
            state.header = next(reader, None)
            if state.header is None:
                return
            for key in SERIES_KEYS:
                index = _match_column(state.header, key)
                if index is not None:
                    state.columns[key] = index
        width = len(state.header)
        power_at = state.columns.get(POWER)
        for row in reader:
            if len(row) != width:
                continue
            t = _epoch(row[0])
            if t is None:
                continue
            minute = int(t // MINUTE_S) * MINUTE_S
            bucket = self.buckets.get(minute)
            if bucket is None:
                bucket = [None] * len(SERIES_KEYS) + [0.0]
                self.buckets[minute] = bucket
            for i, key in enumerate(SERIES_KEYS):
                at = state.columns.get(key)
                if at is None:
                    continue
                value = _float(row[at])
                if value is None:
                    continue
                stats = bucket[i]
                if stats is None:
                    bucket[i] = [value, 1, value, value]
                else:
                    stats[SUM] += value
                    stats[COUNT] += 1
                    stats[LOW] = min(stats[LOW], value)
                    stats[HIGH] = max(stats[HIGH], value)
            if power_at is not None and state.last_t is not None:
                dt = t - state.last_t
                power = _float(row[power_at])
                if power is not None and 0 < dt <= MAX_SAMPLE_GAP_S:
                    bucket[ENERGY] += power * dt
            state.last_t = t


def _mean(stats: list[float] | None) -> float | None:
    return stats[SUM] / stats[COUNT] if stats else None


def series(buckets: dict[int, list[Any]]) -> dict[str, Any]:
    """Columns per series, one entry per minute that has data."""
    times = sorted(buckets)
    out: dict[str, Any] = {"t": times}
    for i, key in enumerate(SERIES_KEYS):
        rows = [buckets[t][i] for t in times]
        if all(stats is None for stats in rows):
            continue
        out[key] = {
            "mean": [_r(_mean(s), 1) for s in rows],
            "min": [_r(s[LOW], 1) if s else None for s in rows],
            "max": [_r(s[HIGH], 1) if s else None for s in rows],
        }
    total = 0.0
    kwh = []
    for t in times:
        total += buckets[t][ENERGY]
        kwh.append(round(total / J_PER_KWH, 4))
    out["kwh"] = kwh
    return out


# ----------------------------------------------------------------- phases


@dataclass
class Phase:
    kind: str
    label: str
    start: float
    end: float
    detail: str = ""
    count: int = 0
    ref: str = ""
    """The Studio job id, when the phase is one."""


def _merge(
    spans: list[tuple[float, float]], gap_s: float
) -> list[tuple[float, float, int]]:
    """Spans closer than ``gap_s`` joined, with how many were joined."""
    merged: list[list[float]] = []
    for start, end in sorted(spans):
        if merged and start - merged[-1][1] <= gap_s:
            merged[-1][1] = max(merged[-1][1], end)
            merged[-1][2] += 1
        else:
            merged.append([start, end, 1])
    return [(a, b, int(n)) for a, b, n in merged]


def _jsonl(path: Path) -> Iterable[dict[str, Any]]:
    try:
        with path.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(item, dict):
                    yield item
    except OSError:
        return


@dataclass
class Episode:
    dataset: str
    start: float
    end: float


def read_recordings(root: Path) -> list[Episode]:
    """Episodes kept: a start, then a stop that raised the dataset's count.
    An episode discarded with an error has no count increase."""
    episodes = []
    started: dict[str, float] = {}
    counts: dict[str, int] = {}
    for item in _jsonl(root / RECORDING_EVENTS):
        wall_ns = item.get("wall_ns")
        if not isinstance(wall_ns, int | float):
            continue
        t = wall_ns / 1e9
        dataset = str(item.get("dataset") or item.get("dataset_id") or "")
        done = item.get("episodes_recorded")
        done = done if isinstance(done, int) else None
        if item.get("is_recording"):
            started[dataset] = t
            if done is not None:
                counts.setdefault(dataset, done)
            continue
        begin = started.pop(dataset, None)
        before = counts.get(dataset)
        if done is not None:
            counts[dataset] = done
        kept = done is not None and (before is None or done > before)
        if begin is not None and kept and not item.get("error"):
            episodes.append(Episode(dataset, begin, t))
    return episodes


def recording_phases(episodes: list[Episode]) -> list[Phase]:
    phases = []
    by_set: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for ep in episodes:
        by_set[ep.dataset].append((ep.start, ep.end))
    for dataset, spans in by_set.items():
        for start, end, n in _merge(spans, RECORDING_MERGE_S):
            word = "episode" if n == 1 else "episodes"
            phases.append(
                Phase(RECORDING, dataset, start, end, f"{n} {word}", n)
            )
    return phases


@dataclass
class Studio:
    """What Studio's database says: model names and training jobs."""

    names: dict[str, str] = field(default_factory=dict)
    policies: dict[str, str] = field(default_factory=dict)
    created: dict[str, float] = field(default_factory=dict)
    jobs: list[Phase] = field(default_factory=list)
    """Training on the station (``TRAINING``) and in the cloud (``CLOUD``)."""
    model_jobs: dict[str, str] = field(default_factory=dict)
    """Model id to the id of the job that trained it."""


def read_studio(root: Path) -> Studio:
    studio = Studio()
    path = root / STUDIO_DB
    if not path.is_file():
        return studio
    try:
        db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    except sqlite3.Error:
        return studio
    try:
        try:
            models = db.execute(
                "select id, name, policy, created_at, train_job_id from models"
            ).fetchall()
        except sqlite3.OperationalError:  # an older Studio schema
            models = db.execute(
                "select id, name, policy, created_at, null from models"
            ).fetchall()
        for model_id, name, policy, created, job in models:
            studio.names[model_id] = name
            if job:
                studio.model_jobs[model_id] = job
            studio.policies[model_id] = policy
            t = _epoch(str(created)) if created else None
            if t is not None:
                studio.created[model_id] = t
        rows = db.execute(
            "select id, status, start_time, end_time, payload from jobs"
            " where type = 'training'"
        ).fetchall()
    except sqlite3.Error as error:
        print(f"weekend: studio database: {error}")
        rows = []
    finally:
        db.close()
    for job_id, status, start, end, payload in rows:
        begin = _epoch(str(start)) if start else None
        finish = _epoch(str(end)) if end else None
        if begin is None or finish is None or finish <= begin:
            continue  # imported models have no run
        try:
            info = json.loads(payload or "{}")
        except json.JSONDecodeError:
            info = {}
        policy = info.get("policy") or ""
        studio.jobs.append(
            Phase(
                CLOUD if info.get("remote_job_id") else TRAINING,
                str(info.get("model_name") or "training"),
                begin,
                finish,
                f"{policy}, {status}",
                ref=str(job_id),
            )
        )
    return studio


def _record_time(item: dict[str, Any]) -> float | None:
    record = item.get("record")
    if not isinstance(record, dict):
        return None
    stamp = (record.get("time") or {}).get("timestamp")
    return float(stamp) if isinstance(stamp, int | float) else None


def _message(item: dict[str, Any]) -> str:
    record = item.get("record")
    return str(record.get("message", "")) if isinstance(record, dict) else ""


def job_log_phases(root: Path) -> list[Phase]:
    """Training spans from Studio's per-job logs, first to last line."""
    phases = []
    folder = root / JOB_LOGS
    for path in sorted(folder.glob("*.log")) if folder.is_dir() else []:
        times = [t for item in _jsonl(path) if (t := _record_time(item))]
        if len(times) > 1:
            phases.append(
                Phase(TRAINING, _short(path.stem), min(times), max(times))
            )
    return phases


@dataclass
class PolicyRun:
    model: str
    start: float
    end: float
    backend: str = ""
    device: str = ""


def read_policy_runs(root: Path, names: dict[str, str]) -> list[PolicyRun]:
    """Studio's model worker sessions: load to stop, with the device."""
    runs = []
    open_runs: dict[str, PolicyRun] = {}
    last = None
    for item in _jsonl(root / INFERENCE_LOG):
        t = _record_time(item)
        if t is None:
            continue
        last = t
        text = _message(item)
        if found := WORKER_START.search(text):
            model_id = found.group(1)
            name = names.get(model_id, _short(model_id))
            open_runs[model_id] = PolicyRun(name, t, t)
        elif found := WORKER_STOP.search(text):
            run = open_runs.pop(found.group(1), None)
            if run is not None:
                run.end = t
                runs.append(run)
        elif found := MANIFEST.search(text):
            for run in open_runs.values():
                if not run.backend:
                    run.backend = found.group(1)
                    run.device = found.group(2).upper()
    for run in open_runs.values():
        run.end = last or run.start
        runs.append(run)
    return sorted(runs, key=lambda r: r.start)


def policy_phases(runs: list[PolicyRun]) -> list[Phase]:
    return [
        Phase(
            POLICY,
            run.model,
            run.start,
            run.end,
            " on ".join(x for x in (run.backend, run.device) if x),
        )
        for run in runs
        if run.end > run.start
    ]


def _csv_rows(path: Path) -> list[dict[str, str]]:
    try:
        with path.open(newline="", encoding="utf-8", errors="replace") as f:
            return [row for row in csv.DictReader(f) if None not in row]
    except OSError:
        return []


@dataclass
class Cycle:
    start: float
    end: float
    grasp_attempts: float | None


def read_cycles(monitor: Path) -> list[Cycle]:
    cycles = []
    for row in _csv_rows(monitor / CYCLES_FILE):
        start = _epoch(row.get("start_utc", ""))
        end = _epoch(row.get("end_utc", ""))
        if start is None or end is None or end < start:
            continue
        cycles.append(Cycle(start, end, _float(row.get("grasp_attempts"))))
    return cycles


def loop_phases(cycles: list[Cycle]) -> list[Phase]:
    spans = [(c.start, c.end) for c in cycles]
    return [
        Phase(LOOP, "Closed loop", a, b, f"{n} blocks", n)
        for a, b, n in _merge(spans, LOOP_MERGE_S)
    ]


@dataclass
class TrialRow:
    start: float
    truth: str
    bowl: str
    true_type: str
    predicted_type: str


def read_trials(monitor: Path) -> list[TrialRow]:
    trials = []
    for path in sorted(monitor.glob(f"{Path(TRIALS_FILE).stem}*.csv")):
        for row in _csv_rows(path):
            start = _epoch(row.get("start_utc", ""))
            if start is None or row.get("truth") not in (GOOD, BAD):
                continue
            trials.append(
                TrialRow(
                    start,
                    row["truth"],
                    row.get("bowl", ""),
                    row.get("true_type", ""),
                    row.get("predicted_type", ""),
                )
            )
    return trials


@dataclass
class StepRow:
    t: float
    model: str
    device: str
    precision: str
    ms: float


def read_steps(monitor: Path) -> list[StepRow]:
    steps = []
    for row in _csv_rows(monitor / STEPS_FILE):
        t = _epoch(row.get("time_utc", ""))
        ms = _float(row.get("duration_ms"))
        if t is None or ms is None:
            continue
        steps.append(
            StepRow(
                t,
                row.get("model", ""),
                row.get("device", "").upper(),
                row.get("precision", ""),
                ms,
            )
        )
    return steps


def latency(steps: list[StepRow]) -> list[dict[str, Any]]:
    samples: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for s in steps:
        samples[(s.model, s.device, s.precision)].append(s.ms)
    out = []
    for (model, device, precision), values in sorted(samples.items()):
        p50, p95 = p50_p95(values)
        out.append(
            {
                "model": model,
                "device": device,
                "precision": precision,
                "p50_ms": _r(p50),
                "p95_ms": _r(p95),
                "n": len(values),
            }
        )
    return out


# ----------------------------------------------------------------- models


@dataclass
class Curve:
    id: str
    name: str
    policy: str
    created: float | None
    source: str
    train: list[list[float]]
    val: list[list[float]]
    final_loss: float | None = None


def _downsample(points: list[tuple[float, float]], most: int) -> list:
    """Means over equal runs of points, at most ``most`` of them."""
    if len(points) <= most:
        return [[_r(x, 0), _r(y, 5)] for x, y in points]
    out = []
    size = len(points) / most
    for i in range(most):
        chunk = points[int(i * size) : int((i + 1) * size)]
        if chunk:
            out.append(
                [
                    _r(chunk[-1][0], 0),
                    _r(statistics.fmean(y for _, y in chunk), 5),
                ]
            )
    return out


def _policy_from_hparams(path: Path) -> str:
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return ""
    if "vlm_model_name" in text:
        return "smolvla"
    if "vision_backbone" in text:
        return "act"
    return ""


def read_curves(root: Path, studio: Studio) -> list[Curve]:
    """Loss per step for each trained model, duplicates dropped (a model
    pulled from the cloud and imported has the same metrics twice)."""
    curves: list[Curve] = []
    seen: set[tuple] = set()
    for folder in MODEL_FOLDERS:
        base = root / folder
        if not base.is_dir():
            continue
        for metrics in sorted(base.glob("*/version_*/metrics.csv")):
            model_dir = metrics.parents[1]
            train: list[tuple[float, float]] = []
            val: list[tuple[float, float]] = []
            for row in _csv_rows(metrics):
                step = _float(row.get("step"))
                if step is None:
                    continue
                loss = _float(row.get("train/loss"))
                if loss is not None:
                    train.append((step, loss))
                check = _float(row.get("val/loss"))
                if check is not None:
                    val.append((step, check))
            if not train and not val:
                continue
            key = tuple(train[:CURVE_POINTS])
            if key in seen:
                continue
            seen.add(key)
            model_id = model_dir.name
            try:
                mtime = metrics.stat().st_mtime
            except OSError:
                mtime = None
            curves.append(
                Curve(
                    id=model_id,
                    name=studio.names.get(model_id) or _display(model_id),
                    policy=studio.policies.get(model_id)
                    or _policy_from_hparams(metrics.with_name("hparams.yaml")),
                    created=studio.created.get(model_id, mtime),
                    source=folder.parts[0],
                    train=_downsample(train, CURVE_POINTS),
                    val=_downsample(val, CURVE_POINTS),
                    final_loss=_r(train[-1][1], 5) if train else None,
                )
            )
    known = {c.id for c in curves}
    for model_id, name in studio.names.items():
        if model_id not in known and not any(c.name == name for c in curves):
            curves.append(
                Curve(
                    model_id,
                    name,
                    studio.policies.get(model_id, ""),
                    studio.created.get(model_id),
                    STUDIO_DB.parts[0],
                    [],
                    [],
                )
            )
    return sorted(curves, key=lambda c: c.created or 0.0)


# ---------------------------------------------------------------- anomaly


def read_anomaly(root: Path) -> list[dict[str, Any]]:
    """Mean image AUROC per run, camera and model, over bricks."""
    paths = [
        path
        for depth in range(1, RESULTS_DEPTH + 1)
        for path in sorted(
            root.glob("/".join(["*"] * depth) + "/" + RESULTS_FILE)
        )
        if MONITOR not in path.relative_to(root).parts
    ]
    groups: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    for path in paths:
        source = str(path.parent.relative_to(root))
        for row in _csv_rows(path):
            if _float(row.get("image_AUROC")) is None:
                continue
            key = (
                source,
                row.get("camera", ""),
                row.get("model", ""),
                row.get("train", ""),
                row.get("test_source", ""),
            )
            groups[key].append(row)
    out = []
    for (source, camera, model, train, test), rows in sorted(groups.items()):
        auroc = [_float(r.get("image_AUROC")) or 0.0 for r in rows]
        f1 = [v for r in rows if (v := _float(r.get("image_F1"))) is not None]
        out.append(
            {
                "source": source,
                "camera": camera,
                "model": model,
                "train": train,
                "test": test,
                "auroc_mean": _r(statistics.fmean(auroc), 3),
                "auroc_min": _r(min(auroc), 3),
                "auroc_max": _r(max(auroc), 3),
                "f1_mean": _r(statistics.fmean(f1), 3) if f1 else None,
                "bricks": len(rows),
            }
        )
    return out


# ---------------------------------------------------------------- windows


@dataclass
class Sources:
    buckets: dict[int, list[Any]]
    episodes: list[Episode]
    curves: list[Curve]
    runs: list[PolicyRun]
    jobs: list[Phase]
    cycles: list[Cycle]
    trials: list[TrialRow]
    steps: list[StepRow]


def _inside(t: float | None, start: float | None, end: float | None) -> bool:
    if t is None:
        return False
    return (start is None or t >= start) and (end is None or t < end)


def _overlap(
    a: float, b: float, start: float | None, end: float | None
) -> float:
    lo = a if start is None else max(a, start)
    hi = b if end is None else min(b, end)
    return max(0.0, hi - lo)


def _pct(part: float, whole: float) -> float | None:
    return PERCENT * part / whole if whole else None


def window(src: Sources, start: float | None, end: float | None) -> dict:
    """Story numbers and the KPI values for the scorecard in a window."""
    keys = [t for t in src.buckets if _inside(t, start, end)]
    rows = [src.buckets[t] for t in keys]

    def pooled(i: int) -> float | None:
        stats = [b[i] for b in rows if b[i]]
        count = sum(s[COUNT] for s in stats)
        return sum(s[SUM] for s in stats) / count if count else None

    temps = [_mean(b[SERIES_KEYS.index(TEMP)]) for b in rows]
    temps = [t for t in temps if t is not None]
    peaks = [b[SERIES_KEYS.index(TEMP)] for b in rows]
    peak = max((s[HIGH] for s in peaks if s), default=None)
    npu_means = [_mean(b[SERIES_KEYS.index(NPU)]) for b in rows]
    npu_hours = sum(v for v in npu_means if v) / PERCENT * MINUTE_S / HOUR_S
    energy_j = sum(b[ENERGY] for b in rows)
    power = pooled(SERIES_KEYS.index(POWER))

    episodes = [e for e in src.episodes if _inside(e.end, start, end)]
    models = [c for c in src.curves if _inside(c.created, start, end)]
    runs = [r for r in src.runs if _inside(r.start, start, end)]
    jobs = src.jobs
    cycles = [c for c in src.cycles if _inside(c.start, start, end)]
    trials = [t for t in src.trials if _inside(t.start, start, end)]
    steps = [s for s in src.steps if _inside(s.t, start, end)]

    def busy(spans: Iterable[tuple[float, float]]) -> float:
        return sum(_overlap(a, b, start, end) for a, b in spans) / HOUR_S

    run_s = sum(_overlap(r.start, r.end, start, end) for r in runs)
    accel_run_s = sum(
        _overlap(r.start, r.end, start, end)
        for r in runs
        if r.device in ACCELERATORS
    )
    if steps:
        accel = _pct(sum(s.device in ACCELERATORS for s in steps), len(steps))
    else:
        accel = _pct(accel_run_s, run_s)
    openvino = _pct(sum(r.backend == OPENVINO for r in runs), len(runs))
    detect = [
        s.ms for s in steps if any(h in s.model.lower() for h in DETECT_HINTS)
    ]
    durations = [c.end - c.start for c in cycles]
    cycle_p50 = p50_p95(durations)[0] if durations else None
    grasps = [c.grasp_attempts for c in cycles if c.grasp_attempts]
    loop_s = sum(b - a for a, b in _spans(cycles))
    bad = [t for t in trials if t.truth == BAD]
    good = [t for t in trials if t.truth == GOOD]
    typed = [t for t in bad if t.true_type and t.predicted_type]
    loop_power = _loop_power(src.buckets, cycles)

    kpis: dict[str, float | None] = {
        "success_pct": _pct(
            sum(t.truth == t.bowl for t in trials), len(trials)
        ),
        "escape_pct": _pct(sum(t.bowl == GOOD for t in bad), len(bad)),
        "overkill_pct": _pct(sum(t.bowl == BAD for t in good), len(good)),
        "cycle_p50_s": cycle_p50,
        "first_grasp_pct": _pct(sum(g == 1 for g in grasps), len(grasps)),
        "type_acc_pct": _pct(
            sum(t.true_type == t.predicted_type for t in typed), len(typed)
        ),
        "accel_share_pct": accel,
        "npu_busy_pct": pooled(SERIES_KEYS.index(NPU)),
        "openvino_share_pct": openvino,
        "detect_p50_ms": p50_p95(detect)[0] if detect else None,
        "power_w": power,
        "energy_j_per_block": (
            loop_power * statistics.fmean(durations)
            if loop_power is not None and durations
            else None
        ),
        "thermal_headroom_c": TJMAX_C - max(temps) if temps else None,
        "throughput_bpm": (
            len(cycles) * MINUTE_S / loop_s if loop_s > 0 else None
        ),
        "episodes": float(len(episodes)) if src.episodes else None,
        "models_trained": float(len(models)) if src.curves else None,
    }
    story = {
        "hours_monitored": _r(len(rows) * MINUTE_S / HOUR_S, 1),
        "energy_kwh": _r(energy_j / J_PER_KWH, 3),
        "mean_power_w": _r(power, 1),
        "peak_temp_c": _r(peak, 1),
        "npu_busy_hours": _r(npu_hours, 2),
        "episodes": len(episodes),
        "recording_hours": _r(busy((e.start, e.end) for e in episodes), 2),
        "models_trained": len(models),
        "training_hours_station": _r(
            busy((j.start, j.end) for j in jobs if j.kind == TRAINING), 1
        ),
        "training_hours_cloud": _r(
            busy((j.start, j.end) for j in jobs if j.kind == CLOUD), 1
        ),
        "policy_runs": len(runs),
        "policy_hours": _r(run_s / HOUR_S, 2),
        "blocks_sorted": len(cycles),
        "trials": len(trials),
    }
    card = score(kpis)
    return {
        "story": story,
        "kpis": {k: _r(v) for k, v in kpis.items()},
        "scorecard": asdict(card),
    }


def _spans(cycles: list[Cycle]) -> list[tuple[float, float]]:
    return [(a, b) for a, b, _ in _merge([(c.start, c.end) for c in cycles], 0)]


def _loop_power(
    buckets: dict[int, list[Any]], cycles: list[Cycle]
) -> float | None:
    """Mean package power over the minutes the cell sorted blocks."""
    minutes = {
        m
        for c in cycles
        for m in range(
            int(c.start // MINUTE_S) * MINUTE_S, int(c.end) + 1, MINUTE_S
        )
    }
    stats = [
        buckets[m][SERIES_KEYS.index(POWER)] for m in minutes if m in buckets
    ]
    stats = [s for s in stats if s]
    count = sum(s[COUNT] for s in stats)
    return sum(s[SUM] for s in stats) / count if count else None


def _days(src: Sources, zone: tzinfo) -> list[date]:
    """Each local day with any data."""
    times = list(src.buckets)
    times += [e.start for e in src.episodes]
    times += [c.start for c in src.cycles]
    times += [r.start for r in src.runs]
    return sorted({datetime.fromtimestamp(t, zone).date() for t in times})


def _midnight(day: date, zone: tzinfo) -> float:
    """Local midnight starting ``day`` as epoch seconds (DST safe)."""
    return datetime(day.year, day.month, day.day, tzinfo=zone).timestamp()


def _day_title(day: date) -> str:
    return f"{day:%a} {day.day} {day:%b}"


# ------------------------------------------------------------------ build


def _sources_signature(root: Path) -> list[list[Any]]:
    """Every input file with its mtime and size, to tell when to rebuild."""
    monitor = root / MONITOR
    paths: list[Path] = []
    if monitor.is_dir():
        paths += [p for p in monitor.glob("*.csv*") if p.name != CACHE_FILE]
    paths += [root / RECORDING_EVENTS, root / STUDIO_DB, root / INFERENCE_LOG]
    paths.append(monitor / MODAL_APPS_FILE)
    if (root / JOB_LOGS).is_dir():
        paths += list((root / JOB_LOGS).glob("*.log"))
    for folder in MODEL_FOLDERS:
        if (root / folder).is_dir():
            paths += list((root / folder).glob("*/version_*/metrics.csv"))
    for depth in range(1, RESULTS_DEPTH + 1):
        paths += list(root.glob("/".join(["*"] * depth) + "/" + RESULTS_FILE))
    out = []
    for path in sorted(set(paths)):
        try:
            stat = path.stat()
        except OSError:
            continue
        out.append([str(path), stat.st_mtime, stat.st_size])
    return out


def build(root: Path, buckets: MonitorBuckets | None = None) -> dict:
    """The weekend JSON from the logs under the data root ``root``.

    Pass the same ``buckets`` again to only read new monitor rows.
    """
    started = time.perf_counter()
    buckets = buckets or MonitorBuckets()
    monitor = root / MONITOR
    if monitor.is_dir():
        buckets.update(monitor)
    studio = read_studio(root)
    from shalemaro.bench.modal_runs import read_modal

    jobs = studio.jobs or job_log_phases(root)
    episodes = read_recordings(root)
    runs = read_policy_runs(root, studio.names)
    cycles = read_cycles(monitor)
    steps = read_steps(monitor)
    modal = read_modal(root, studio, runs, steps)
    jobs = jobs + modal.phases
    src = Sources(
        buckets=buckets.buckets,
        episodes=episodes,
        curves=read_curves(root, studio),
        runs=runs,
        jobs=jobs,
        cycles=cycles,
        trials=read_trials(monitor),
        steps=steps,
    )
    phases = (
        recording_phases(episodes)
        + jobs
        + policy_phases(runs)
        + loop_phases(cycles)
    )
    phases.sort(key=lambda p: p.start)
    windows = [
        {
            "key": "weekend",
            "title": "Weekend",
            "start": None,
            "end": None,
            **window(src, None, None),
        }
    ]
    zone = local_zone()
    for day in _days(src, zone):
        start = _midnight(day, zone)
        end = _midnight(day + DAY, zone)
        windows.append(
            {
                "key": day.isoformat(),
                "title": _day_title(day),
                "start": start,
                "end": end,
                **window(src, start, end),
            }
        )
    times = sorted(buckets.buckets)
    spans = [p.start for p in phases] + [p.end for p in phases]
    first = min(times[:1] + spans, default=None)
    last = max(times[-1:] + spans, default=None)
    return {
        "schema": SCHEMA,
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "build_s": round(time.perf_counter() - started, 3),
        "range": {"start": first, "end": last},
        "tjmax_c": TJMAX_C,
        "timezone": LOCAL_ZONE,
        "series": series(buckets.buckets),
        "phases": [asdict(p) for p in phases],
        "windows": windows,
        "models": [asdict(c) for c in src.curves],
        "anomaly": read_anomaly(root),
        "latency": latency(src.steps),
        "modal": modal.summary,
    }


def empty() -> dict:
    """The shape of ``build`` with no data at all."""
    return build(Path("/nonexistent-shalemaro-data"))


class WeekendCache:
    """``build`` for the HMI: rebuilt when a source changes, at most once
    per ``min_interval_s``, and kept in ``monitor/weekend.json``."""

    def __init__(
        self,
        root: Path,
        min_interval_s: float = MIN_REBUILD_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.root = root
        self.min_interval_s = min_interval_s
        self.clock = clock
        self.buckets = MonitorBuckets()
        self.lock = threading.Lock()
        self.text: str | None = None
        self.signature: list | None = None
        self.checked: float | None = None
        self.builds = 0

    @property
    def path(self) -> Path:
        return self.root / MONITOR / CACHE_FILE

    def get(self) -> str:
        """The weekend JSON as text."""
        with self.lock:
            now = self.clock()
            fresh = (
                self.checked is not None
                and now - self.checked < self.min_interval_s
            )
            if self.text is not None and fresh:
                return self.text
            self.checked = now
            signature = _sources_signature(self.root)
            if self.text is None:
                self.text = self._load(signature)
                if self.text is not None:
                    self.signature = signature
            if self.text is None or signature != self.signature:
                data = build(self.root, self.buckets)
                self.builds += 1
                self.text = json.dumps(data, separators=(",", ":"))
                self.signature = signature
                self._save(signature)
            return self.text

    def _load(self, signature: list) -> str | None:
        try:
            cached = json.loads(self.path.read_text())
        except (OSError, json.JSONDecodeError):
            return None
        if cached.get("sources") != signature:
            return None
        return json.dumps(cached.get("data"), separators=(",", ":"))

    def _save(self, signature: list) -> None:
        if not self.path.parent.is_dir():
            return
        temp = self.path.with_suffix(".tmp")
        try:
            with temp.open("w", newline="\n") as handle:
                handle.write('{"sources":')
                json.dump(signature, handle)
                handle.write(',"data":')
                handle.write(self.text or "null")
                handle.write("}")
            temp.replace(self.path)
        except OSError as error:
            print(f"weekend: cannot write {self.path}: {error}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    root = args.root or data_dir()
    data = build(root)
    text = json.dumps(data, separators=(",", ":"))
    out = args.out or root / MONITOR / CACHE_FILE
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, newline="\n")
    whole = data["windows"][0]
    print(f"Built in {data['build_s']:.2f} s, {len(text) / 1024:.0f} KiB")
    print(f"Wrote {out}")
    for key, value in whole["story"].items():
        print(f"  {key}: {value}")
    for w in data["windows"]:
        total = w["scorecard"]["total"]
        shown = "n/a" if total is None else f"{total:.1f}"
        print(f"  score {w['title']}: {shown} / 100")


if __name__ == "__main__":
    main()
