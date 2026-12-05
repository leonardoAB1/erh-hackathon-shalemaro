"""Always-on system monitor: energy, temperature, CPU, GPU, NPU, memory.

Samples sysfs and procfs once per interval and appends one CSV row per sample
to `monitor-<start time>.csv` in the monitor folder. Sources the machine
does not have are skipped. Run with `pixi run monitor`.
"""

import argparse
import csv
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from shalemaro.bench.paths import monitor_dir

DEFAULT_INTERVAL_S = 1.0
MICRO = 1e-6
MILLI = 1e-3
KILO = 1e3
PERCENT = 100.0


def _read_int(path: Path) -> int | None:
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


@dataclass
class RaplDomain:
    """One RAPL energy counter, unwrapped into a running total in joules."""

    name: str
    energy_file: Path
    max_range_uj: int
    _last_uj: int | None = None
    _total_uj: int = 0

    def read_total_j(self) -> float | None:
        raw = _read_int(self.energy_file)
        if raw is None:
            return None
        if self._last_uj is not None:
            delta = raw - self._last_uj
            if delta < 0:
                delta += self.max_range_uj
            self._total_uj += delta
        self._last_uj = raw
        return self._total_uj * MICRO


@dataclass
class CpuTimes:
    """Busy and total jiffies from the first line of /proc/stat."""

    busy: int
    total: int


def read_cpu_times(proc: Path) -> CpuTimes | None:
    line = _read_text(proc / "stat")
    if line is None:
        return None
    fields = [int(v) for v in line.splitlines()[0].split()[1:]]
    idle_index = 3
    iowait_index = 4
    idle = fields[idle_index] + fields[iowait_index]
    total = sum(fields)
    return CpuTimes(busy=total - idle, total=total)


def read_mem_used_pct(proc: Path) -> float | None:
    text = _read_text(proc / "meminfo")
    if text is None:
        return None
    values = {}
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        values[key] = int(rest.split()[0])
    if "MemTotal" not in values or "MemAvailable" not in values:
        return None
    used = values["MemTotal"] - values["MemAvailable"]
    return PERCENT * used / values["MemTotal"]


@dataclass
class Sources:
    """Everything the monitor found on this machine."""

    rapl: list[RaplDomain] = field(default_factory=list)
    temps: dict[str, Path] = field(default_factory=dict)
    cpu_freqs: list[Path] = field(default_factory=list)
    gpu_freqs: dict[str, Path] = field(default_factory=dict)
    npu_busy: dict[str, Path] = field(default_factory=dict)
    has_proc: bool = False

    def describe(self) -> list[str]:
        found = [
            f"RAPL: {', '.join(d.name for d in self.rapl) or 'none'}",
            f"temperatures: {len(self.temps)}",
            f"CPU frequency: {'yes' if self.cpu_freqs else 'no'}",
            f"GPU frequency: {', '.join(self.gpu_freqs) or 'none'}",
            f"NPU: {', '.join(self.npu_busy) or 'none'}",
        ]
        return found


def discover(root: Path = Path("/")) -> Sources:
    sys_dir = root / "sys"
    sources = Sources(has_proc=(root / "proc" / "stat").exists())

    powercap = sys_dir / "class" / "powercap"
    for zone in sorted(powercap.glob("intel-rapl:*")):
        energy = zone / "energy_uj"
        name = _read_text(zone / "name")
        max_range = _read_int(zone / "max_energy_range_uj")
        if name and max_range and _read_int(energy) is not None:
            sources.rapl.append(RaplDomain(name, energy, max_range))

    for hwmon in sorted((sys_dir / "class" / "hwmon").glob("hwmon*")):
        chip = _read_text(hwmon / "name") or hwmon.name
        for temp in sorted(hwmon.glob("temp*_input")):
            label_file = temp.with_name(temp.name.replace("_input", "_label"))
            label = _read_text(label_file) or temp.name.split("_")[0]
            key = f"{chip}_{label}".replace(" ", "_").lower()
            sources.temps[key] = temp

    cpu_dir = sys_dir / "devices" / "system" / "cpu"
    sources.cpu_freqs = sorted(
        cpu_dir.glob("cpu[0-9]*/cpufreq/scaling_cur_freq")
    )

    drm = sys_dir / "class" / "drm"
    for card in sorted(drm.glob("card[0-9]")):
        i915 = card / "gt_cur_freq_mhz"
        xe = card / "device" / "tile0" / "gt0" / "freq0" / "cur_freq"
        for candidate in (i915, xe):
            if candidate.exists():
                sources.gpu_freqs[card.name] = candidate
                break

    accel = sys_dir / "class" / "accel"
    for device in sorted(accel.glob("accel*")):
        busy = device / "device" / "npu_busy_time_us"
        if busy.exists():
            sources.npu_busy[device.name] = busy

    return sources


@dataclass
class Monitor:
    """Turns successive reads of the sources into CSV rows."""

    sources: Sources
    root: Path = Path("/")
    _last_time: float | None = None
    _last_energy: dict[str, float] = field(default_factory=dict)
    _last_cpu: CpuTimes | None = None
    _last_npu: dict[str, int] = field(default_factory=dict)

    def columns(self) -> list[str]:
        cols = ["time_utc"]
        for domain in self.sources.rapl:
            cols += [f"energy_j_{domain.name}", f"power_w_{domain.name}"]
        cols += [f"temp_c_{key}" for key in self.sources.temps]
        if self.sources.has_proc:
            cols += ["cpu_util_pct", "mem_used_pct"]
        if self.sources.cpu_freqs:
            cols.append("cpu_freq_mhz")
        cols += [f"gpu_freq_mhz_{card}" for card in self.sources.gpu_freqs]
        cols += [f"npu_busy_pct_{dev}" for dev in self.sources.npu_busy]
        return cols

    def sample(self, now: Callable[[], float] = time.monotonic) -> dict:
        t = now()
        elapsed = None if self._last_time is None else t - self._last_time
        row: dict[str, object] = {
            "time_utc": datetime.now(UTC).isoformat(timespec="milliseconds")
        }

        for domain in self.sources.rapl:
            total = domain.read_total_j()
            row[f"energy_j_{domain.name}"] = total
            previous = self._last_energy.get(domain.name)
            if total is not None and previous is not None and elapsed:
                row[f"power_w_{domain.name}"] = (total - previous) / elapsed
            if total is not None:
                self._last_energy[domain.name] = total

        for key, path in self.sources.temps.items():
            milli_c = _read_int(path)
            if milli_c is not None:
                row[f"temp_c_{key}"] = milli_c * MILLI

        proc = self.root / "proc"
        if self.sources.has_proc:
            cpu = read_cpu_times(proc)
            if cpu and self._last_cpu and cpu.total > self._last_cpu.total:
                busy = cpu.busy - self._last_cpu.busy
                total = cpu.total - self._last_cpu.total
                row["cpu_util_pct"] = PERCENT * busy / total
            self._last_cpu = cpu
            row["mem_used_pct"] = read_mem_used_pct(proc)

        freqs = [_read_int(p) for p in self.sources.cpu_freqs]
        freqs_khz = [f for f in freqs if f is not None]
        if freqs_khz:
            row["cpu_freq_mhz"] = sum(freqs_khz) / len(freqs_khz) / KILO

        for card, path in self.sources.gpu_freqs.items():
            row[f"gpu_freq_mhz_{card}"] = _read_int(path)

        for dev, path in self.sources.npu_busy.items():
            busy_us = _read_int(path)
            previous_us = self._last_npu.get(dev)
            if busy_us is not None and previous_us is not None and elapsed:
                busy_s = (busy_us - previous_us) * MICRO
                row[f"npu_busy_pct_{dev}"] = PERCENT * busy_s / elapsed
            if busy_us is not None:
                self._last_npu[dev] = busy_us

        self._last_time = t
        return {
            k: round(v, 3) if isinstance(v, float) else v
            for k, v in row.items()
        }


def run(interval_s: float, root: Path, out_dir: Path) -> None:
    sources = discover(root)
    monitor = Monitor(sources, root)
    started = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_file = out_dir / f"monitor-{started}.csv"
    print(f"Monitoring to {out_file}")
    for line in sources.describe():
        print(f"  {line}")
    if not sources.rapl:
        print("  no RAPL energy: see documentation/setup.md, Monitoring")

    with out_file.open("w", newline="\n") as handle:
        writer = csv.DictWriter(handle, fieldnames=monitor.columns())
        writer.writeheader()
        while True:
            writer.writerow(monitor.sample())
            handle.flush()
            time.sleep(interval_s)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--interval", type=float, default=DEFAULT_INTERVAL_S, help="seconds"
    )
    parser.add_argument("--root", type=Path, default=Path("/"))
    args = parser.parse_args()
    try:
        run(args.interval, args.root, monitor_dir())
    except KeyboardInterrupt:
        print("Stopped")


if __name__ == "__main__":
    main()
