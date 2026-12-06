"""Live metrics for the HMI's performance panel, read from the logs.

Joins what is already written to the monitor folder:

- the newest ``monitor-*.csv`` (``bench/monitor.py``): power, temperatures,
  CPU, GPU frequency, NPU busy and memory
- ``steps.csv`` (``bench/timing.py``, ``orchestrator.log_timing``): latency
  per model, device and precision
- ``cycles.csv`` (``orchestrator.log_cycle``): cycle time, blocks per
  minute, fallbacks
- ``trials*.csv`` (``bench/trials.py``): success, escape, overkill and
  defect type accuracy, when the truth is known

The active models (``models.Registry.views``) give the shares of learned
models on the GPU or NPU and on OpenVINO. ``finish`` turns it all into the
judging scorecard (``bench/scorecard.py``).

Only the tail of each file is read, so a read stays cheap at 1 Hz however
long the station has logged. Every file may be missing; the matching
fields are then None. Rates are fractions from 0 to 1.
"""

import csv
import io
import statistics
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import cache
from pathlib import Path

from shalemaro.bench.scorecard import score
from shalemaro.bench.summary import PACKAGE_DOMAIN, p50_p95, parse_time
from shalemaro.bench.timing import STEPS_FILE
from shalemaro.bench.trials import (
    BAD,
    GOOD,
    OPERATOR_NOTE,
    TRIALS_FILE,
    UNKNOWN_TYPE,
)
from shalemaro.contracts import Metrics, ModelMetric, ModelView
from shalemaro.fsm import Step
from shalemaro.models import Kind
from shalemaro.orchestrator import CYCLES_FILE

MONITOR_TAIL_BYTES = 64 * 1024
STEPS_TAIL_BYTES = 512 * 1024
CYCLES_TAIL_BYTES = 128 * 1024
POWER_WINDOW_ROWS = 30
"""Monitor rows (seconds) averaged for the power behind energy per block."""
STALE_S = 5.0
"""A monitor row older than this is not live any more."""
STEPS_PER_KEY = 200
"""Latency samples per (model, device, precision) for p50 and p95."""
CYCLE_WINDOW = 20
"""Recent cycles behind the cycle time and rate figures."""
SECONDS_PER_MIN = 60.0
PERCENT = 100.0
KIB_PER_GIB = 1024.0 * 1024.0
LEARNED = "learned"
MOTION_STEPS = ("pick", "place")
"""Steps whose strategy ``cycles.csv`` records."""
PACKAGE_TEMP_HINT = "package"
TJMAX_C = 100.0
"""Core Ultra parts throttle near 100 C; headroom is measured to it."""
ACCELERATORS = ("GPU", "NPU")
DETECT_STEP = Step.INSPECT.value
"""``steps.csv`` model name of the timed inspect step, detector included."""
MEMINFO = Path("/proc/meminfo")


def tail_rows(path: Path, max_bytes: int) -> list[dict[str, str]]:
    """The last rows of a CSV, reading at most ``max_bytes`` of its end."""
    try:
        with path.open("rb") as handle:
            header = handle.readline().decode()
            size = handle.seek(0, io.SEEK_END)
            start = max(len(header), size - max_bytes)
            handle.seek(start)
            body = handle.read().decode(errors="replace")
    except OSError:
        return []
    if start > len(header):
        body = body.split("\n", 1)[1] if "\n" in body else ""
    rows = csv.DictReader(io.StringIO(header + body))
    return [row for row in rows if None not in row.values()]


def _float(text: str | None) -> float | None:
    if text is None or text == "":
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _first_column(row: dict[str, str], prefix: str) -> float | None:
    for key, value in row.items():
        if key.startswith(prefix):
            number = _float(value)
            if number is not None:
                return number
    return None


@cache
def mem_total_gib(meminfo: Path = MEMINFO) -> float | None:
    try:
        for line in meminfo.read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) / KIB_PER_GIB
    except (OSError, ValueError, IndexError):
        return None
    return None


@cache
def software_info() -> dict[str, str]:
    """Versions and OpenVINO devices. Never raises; cached for the run."""
    from importlib import metadata

    info: dict[str, str] = {}
    for package in ("openvino", "anomalib", "physicalai"):
        try:
            info[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    try:
        import openvino as ov

        info["devices"] = ", ".join(ov.Core().available_devices)
    except Exception:  # noqa: BLE001 - no OpenVINO, or no device
        pass
    return info


def read_monitor(
    folder: Path, now: datetime
) -> tuple[dict[str, str] | None, float | None]:
    """The newest live monitor row and the recent mean package power."""
    files = sorted(folder.glob("monitor-*.csv"))
    if not files:
        return None, None
    rows = tail_rows(files[-1], MONITOR_TAIL_BYTES)
    if not rows:
        return None, None
    last = rows[-1]
    try:
        age_s = (now - parse_time(last["time_utc"])).total_seconds()
    except (KeyError, ValueError):
        return None, None
    if age_s > STALE_S:
        return None, None
    power_col = f"power_w_{PACKAGE_DOMAIN}"
    powers = [
        p
        for p in (_float(r.get(power_col)) for r in rows[-POWER_WINDOW_ROWS:])
        if p is not None
    ]
    return last, (statistics.fmean(powers) if powers else None)


def fill_monitor(
    metrics: Metrics, row: dict[str, str], mem_total: float | None
) -> None:
    metrics.power_w = _float(row.get(f"power_w_{PACKAGE_DOMAIN}"))
    metrics.cpu_pct = _float(row.get("cpu_util_pct"))
    metrics.gpu_freq_mhz = _first_column(row, "gpu_freq_mhz_")
    metrics.npu_pct = _first_column(row, "npu_busy_pct_")
    mem_pct = _float(row.get("mem_used_pct"))
    if mem_pct is not None and mem_total is not None:
        metrics.mem_used_gb = mem_pct / PERCENT * mem_total
    temps = {
        key.removeprefix("temp_c_"): value
        for key, text in row.items()
        if key.startswith("temp_c_") and (value := _float(text)) is not None
    }
    if temps:
        package = [v for k, v in temps.items() if PACKAGE_TEMP_HINT in k]
        if package:
            metrics.temps_c["cpu_package"] = max(package)
        metrics.temps_c["max"] = max(temps.values())


def read_models(rows: list[dict[str, str]]) -> list[ModelMetric]:
    samples: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for row in rows:
        duration = _float(row.get("duration_ms"))
        if duration is None:
            continue
        key = (
            row.get("model", ""),
            row.get("device", ""),
            row.get("precision", ""),
        )
        samples[key].append(duration)
    models = []
    for (model, device, precision), values in sorted(samples.items()):
        recent = values[-STEPS_PER_KEY:]
        p50, p95 = p50_p95(recent)
        models.append(
            ModelMetric(
                model=model,
                device=device,
                precision=precision,
                input_size="",
                last_ms=recent[-1],
                p50_ms=p50,
                p95_ms=p95,
                count=len(values),
            )
        )
    return models


def detect_p50_ms(rows: list[dict[str, str]]) -> float | None:
    """Median of the recent inspect steps in ``steps.csv``."""
    durations = [
        d
        for r in rows
        if r.get("model") == DETECT_STEP
        and (d := _float(r.get("duration_ms"))) is not None
    ]
    if not durations:
        return None
    return p50_p95(durations[-STEPS_PER_KEY:])[0]


def fill_cycles(metrics: Metrics, path: Path) -> float | None:
    """Cycle figures from the recent cycles; returns the mean cycle time."""
    rows = tail_rows(path, CYCLES_TAIL_BYTES)[-CYCLE_WINDOW:]
    durations = [
        d for r in rows if (d := _float(r.get("duration_s"))) is not None
    ]
    if not durations:
        return None
    metrics.cycle_p50_s, metrics.cycle_p95_s = p50_p95(durations)
    try:
        span_s = (
            parse_time(rows[-1]["end_utc"]) - parse_time(rows[0]["start_utc"])
        ).total_seconds()
    except (KeyError, ValueError):
        span_s = 0.0
    if span_s > 0:
        metrics.blocks_per_min = len(rows) * SECONDS_PER_MIN / span_s
    attempts = [
        a for r in rows if (a := _float(r.get("grasp_attempts"))) is not None
    ]
    attempts = [a for a in attempts if a > 0]
    if attempts:
        metrics.first_grasp_rate = sum(a == 1 for a in attempts) / len(attempts)
    fell_back = [_float(r.get("fallbacks")) or 0.0 for r in rows]
    metrics.fallback_rate["any"] = sum(f > 0 for f in fell_back) / len(rows)
    for step in MOTION_STEPS:
        used = [r.get(f"{step}_strategy", "") for r in rows]
        used = [u for u in used if u]
        if used:
            metrics.fallback_rate[step] = sum(u != LEARNED for u in used) / len(
                used
            )
    return statistics.fmean(durations)


def read_trials(folder: Path) -> list[dict[str, str]]:
    """Trial rows with a truth and a bowl. A truth the operator gave on the
    HMI replaces an earlier row for the same block (same ``start_utc``),
    so a wrong batch truth can be corrected."""
    rows: list[dict[str, str]] = []
    for path in sorted(folder.glob(f"{Path(TRIALS_FILE).stem}*.csv")):
        where: dict[str, int] = {}
        for row in tail_rows(path, CYCLES_TAIL_BYTES):
            if not (row.get("truth") and row.get("bowl")):
                continue
            start = row.get("start_utc", "")
            if OPERATOR_NOTE in row.get("note", "").split() and start in where:
                rows[where[start]] = row
                continue
            where[start] = len(rows)
            rows.append(row)
    return rows


def _share(hits: Iterable[bool]) -> float | None:
    values = list(hits)
    return sum(values) / len(values) if values else None


def read_success(folder: Path) -> float | None:
    """Share of trials sorted into the right bowl, when truth is logged."""
    return _share(r["truth"] == r["bowl"] for r in read_trials(folder))


def fill_trials(metrics: Metrics, rows: list[dict[str, str]]) -> None:
    """Success, escape, overkill and defect type accuracy from trials."""
    metrics.trials = len(rows)
    metrics.success_rate = _share(r["truth"] == r["bowl"] for r in rows)
    bad = [r for r in rows if r["truth"] == BAD]
    good = [r for r in rows if r["truth"] == GOOD]
    metrics.escape_rate = _share(r.get("verdict") == GOOD for r in bad)
    metrics.overkill_rate = _share(r.get("verdict") == BAD for r in good)
    typed = [
        r for r in bad if r.get("true_type") and r["true_type"] != UNKNOWN_TYPE
    ]
    metrics.type_accuracy = _share(
        r.get("predicted_type") == r["true_type"] for r in typed
    )


def fill_models(metrics: Metrics, views: Iterable[ModelView]) -> None:
    """Shares of the active learned models on an accelerator and on
    OpenVINO. Classical (IK) steps are no model and do not count."""
    learned = [v for v in views if v.kind != Kind.IK.value]
    metrics.accel_share = _share(
        v.device.upper().startswith(ACCELERATORS) for v in learned
    )
    metrics.openvino_share = _share(
        v.kind == Kind.OPENVINO.value for v in learned
    )


def kpi_values(metrics: Metrics) -> dict[str, float | None]:
    """The scorecard's KPIs (``bench.scorecard.TARGETS`` keys)."""

    def pct(rate: float | None) -> float | None:
        return None if rate is None else rate * PERCENT

    return {
        "success_pct": pct(metrics.success_rate),
        "escape_pct": pct(metrics.escape_rate),
        "overkill_pct": pct(metrics.overkill_rate),
        "cycle_p50_s": metrics.cycle_p50_s,
        "first_grasp_pct": pct(metrics.first_grasp_rate),
        "type_acc_pct": pct(metrics.type_accuracy),
        "accel_share_pct": pct(metrics.accel_share),
        "npu_busy_pct": metrics.npu_pct,
        "openvino_share_pct": pct(metrics.openvino_share),
        "detect_p50_ms": metrics.detect_p50_ms,
        "power_w": metrics.power_w,
        "energy_j_per_block": metrics.energy_per_block_j,
        "thermal_headroom_c": metrics.thermal_headroom_c,
        "throughput_bpm": metrics.blocks_per_min,
    }


def finish(metrics: Metrics, views: Iterable[ModelView] | None = None) -> None:
    """Derived figures and the scorecard, once the raw figures are in.

    ``views`` are the active models; None keeps the model shares as they
    are."""
    if views is not None:
        fill_models(metrics, views)
    package = metrics.temps_c.get("cpu_package", metrics.temps_c.get("max"))
    metrics.thermal_headroom_c = None if package is None else TJMAX_C - package
    metrics.scorecard = score(kpi_values(metrics))


@dataclass
class MetricsSource:
    """Reads ``Metrics`` from the logs in ``folder`` (the monitor folder)."""

    folder: Path
    clock: Callable[[], datetime] = field(default=lambda: datetime.now(UTC))
    with_software: bool = True

    def read(self) -> Metrics:
        metrics = Metrics()
        row, mean_power = read_monitor(self.folder, self.clock())
        if row is not None:
            fill_monitor(metrics, row, mem_total_gib())
        steps = tail_rows(self.folder / STEPS_FILE, STEPS_TAIL_BYTES)
        metrics.models = read_models(steps)
        metrics.detect_p50_ms = detect_p50_ms(steps)
        mean_cycle_s = fill_cycles(metrics, self.folder / CYCLES_FILE)
        if mean_power is not None and mean_cycle_s is not None:
            metrics.energy_per_block_j = mean_power * mean_cycle_s
        fill_trials(metrics, read_trials(self.folder))
        if self.with_software:
            metrics.software = dict(software_info())
        finish(metrics)
        return metrics
