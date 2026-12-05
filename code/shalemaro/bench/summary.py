"""KPI summary from the monitoring logs for a time window.

    pixi run summary
    pixi run summary --since 2026-12-05T14:00 --until 2026-12-05T15:00

Times are UTC. Without a window, everything logged so far counts.
"""

import argparse
import csv
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from shalemaro.bench.paths import monitor_dir
from shalemaro.bench.timing import STEPS_FILE
from shalemaro.bench.trials import BAD, GOOD, TRIALS_FILE, UNKNOWN_TYPE

PACKAGE_DOMAIN = "package-0"
P95 = 95
PERCENTILES = 100
PERCENT = 100.0


def parse_time(text: str) -> datetime:
    value = datetime.fromisoformat(text)
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def in_window(
    time_text: str, since: datetime | None, until: datetime | None
) -> bool:
    t = parse_time(time_text)
    return (since is None or t >= since) and (until is None or t <= until)


def p50_p95(values: list[float]) -> tuple[float, float]:
    if len(values) == 1:
        return (values[0], values[0])
    cuts = statistics.quantiles(values, n=PERCENTILES, method="inclusive")
    return (statistics.median(values), cuts[P95 - 1])


@dataclass
class Summary:
    blocks: int
    escape_rate_pct: float | None
    overkill_rate_pct: float | None
    type_accuracy_pct: float | None
    defect_pareto: list[tuple[str, int]]
    cycle_time_s: tuple[float, float] | None
    energy_j: float | None
    energy_per_block_j: float | None
    mean_power_w: float | None
    peak_temp_c: dict[str, float]
    latency_ms: dict[tuple[str, str, str], tuple[float, float, int]]


def summarise(
    folder: Path, since: datetime | None, until: datetime | None
) -> Summary:
    trial_files = sorted(folder.glob(f"{Path(TRIALS_FILE).stem}*.csv"))
    trials = [
        r
        for path in trial_files
        for r in read_rows(path)
        if in_window(r["start_utc"], since, until)
    ]
    bad = [r for r in trials if r["truth"] == BAD]
    good = [r for r in trials if r["truth"] == GOOD]
    escapes = sum(r["bowl"] == GOOD for r in bad)
    overkills = sum(r["bowl"] == BAD for r in good)
    typed = [r for r in bad if r.get("true_type") and r.get("predicted_type")]
    type_hits = sum(r["true_type"] == r["predicted_type"] for r in typed)
    pareto = Counter(
        r["predicted_type"] for r in bad if r.get("predicted_type")
    )
    cycles = [
        (parse_time(r["end_utc"]) - parse_time(r["start_utc"])).total_seconds()
        for r in trials
    ]

    samples = []
    for path in sorted(folder.glob("monitor-*.csv")):
        samples += [
            r for r in read_rows(path) if in_window(r["time_utc"], since, until)
        ]

    energy_j = None
    mean_power_w = None
    energy_col = f"energy_j_{PACKAGE_DOMAIN}"
    power_col = f"power_w_{PACKAGE_DOMAIN}"
    energies = [float(r[energy_col]) for r in samples if r.get(energy_col)]
    if len(energies) > 1:
        energy_j = energies[-1] - energies[0]
    powers = [float(r[power_col]) for r in samples if r.get(power_col)]
    if powers:
        mean_power_w = statistics.fmean(powers)

    peak_temp_c: dict[str, float] = {}
    for row in samples:
        for col, value in row.items():
            if col.startswith("temp_c_") and value:
                key = col.removeprefix("temp_c_")
                peak_temp_c[key] = max(peak_temp_c.get(key, 0.0), float(value))

    durations: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for r in read_rows(folder / STEPS_FILE):
        if in_window(r["time_utc"], since, until):
            key = (r["model"], r["device"], r["precision"])
            durations[key].append(float(r["duration_ms"]))
    latency_ms = {
        key: (*p50_p95(values), len(values))
        for key, values in durations.items()
    }

    return Summary(
        blocks=len(trials),
        escape_rate_pct=PERCENT * escapes / len(bad) if bad else None,
        overkill_rate_pct=PERCENT * overkills / len(good) if good else None,
        type_accuracy_pct=(PERCENT * type_hits / len(typed) if typed else None),
        defect_pareto=pareto.most_common(),
        cycle_time_s=p50_p95(cycles) if cycles else None,
        energy_j=energy_j,
        energy_per_block_j=(
            energy_j / len(trials) if energy_j is not None and trials else None
        ),
        mean_power_w=mean_power_w,
        peak_temp_c=peak_temp_c,
        latency_ms=latency_ms,
    )


def _fmt(value: float | None, unit: str) -> str:
    return "n/a" if value is None else f"{value:.1f} {unit}"


def print_summary(s: Summary) -> None:
    print(f"Blocks:            {s.blocks}")
    print(f"Escape rate:       {_fmt(s.escape_rate_pct, '%')}")
    print(f"Overkill rate:     {_fmt(s.overkill_rate_pct, '%')}")
    print(f"Type accuracy:     {_fmt(s.type_accuracy_pct, '%')}")
    for defect, count in s.defect_pareto:
        marker = " (not a known type)" if defect == UNKNOWN_TYPE else ""
        print(f"Defects {defect}: {count}{marker}")
    if s.cycle_time_s:
        p50, p95 = s.cycle_time_s
        print(f"Cycle time:        p50 {p50:.1f} s, p95 {p95:.1f} s")
    print(f"Package energy:    {_fmt(s.energy_j, 'J')}")
    print(f"Energy per block:  {_fmt(s.energy_per_block_j, 'J')}")
    print(f"Mean power:        {_fmt(s.mean_power_w, 'W')}")
    for key, value in sorted(s.peak_temp_c.items()):
        print(f"Peak temp {key}: {value:.1f} C")
    for (model, device, precision), (p50, p95, n) in sorted(
        s.latency_ms.items()
    ):
        print(
            f"Latency {model} on {device} {precision}: "
            f"p50 {p50:.1f} ms, p95 {p95:.1f} ms, n={n}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--since", type=parse_time)
    parser.add_argument("--until", type=parse_time)
    args = parser.parse_args()
    print_summary(summarise(monitor_dir(), args.since, args.until))


if __name__ == "__main__":
    main()
