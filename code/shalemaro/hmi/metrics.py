"""Live metrics for the HMI's performance panel, read from the logs.

Joins what is already written to the monitor folder:

- the newest ``monitor-*.csv`` (``bench/monitor.py``): power, temperatures,
  CPU, GPU frequency, NPU busy and memory
- ``steps.csv`` (``bench/timing.py``, ``orchestrator.log_timing``): latency
  per model, device and precision
- ``cycles.csv`` (``orchestrator.log_cycle``): cycle time, blocks per
  minute, fallbacks
- ``trials*.csv`` (``bench/trials.py``): success, when the truth is known

Only the tail of each file is read, so a read stays cheap at 1 Hz however
long the station has logged. Every file may be missing; the matching
fields are then None. Rates are fractions from 0 to 1.
"""

import csv
import io
import statistics
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import cache
from pathlib import Path

from shalemaro.bench.summary import PACKAGE_DOMAIN, p50_p95, parse_time
from shalemaro.bench.timing import STEPS_FILE
from shalemaro.bench.trials import TRIALS_FILE
from shalemaro.contracts import Metrics, ModelMetric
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


def read_models(path: Path) -> list[ModelMetric]:
    samples: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for row in tail_rows(path, STEPS_TAIL_BYTES):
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


def read_success(folder: Path) -> float | None:
    """Share of trials sorted into the right bowl, when truth is logged."""
    judged = 0
    right = 0
    for path in sorted(folder.glob(f"{Path(TRIALS_FILE).stem}*.csv")):
        for row in tail_rows(path, CYCLES_TAIL_BYTES):
            if row.get("truth") and row.get("bowl"):
                judged += 1
                right += row["truth"] == row["bowl"]
    return right / judged if judged else None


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
        metrics.models = read_models(self.folder / STEPS_FILE)
        mean_cycle_s = fill_cycles(metrics, self.folder / CYCLES_FILE)
        if mean_power is not None and mean_cycle_s is not None:
            metrics.energy_per_block_j = mean_power * mean_cycle_s
        metrics.success_rate = read_success(self.folder)
        if self.with_software:
            metrics.software = dict(software_info())
        return metrics
