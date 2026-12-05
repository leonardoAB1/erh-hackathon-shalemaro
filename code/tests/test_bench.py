from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from shalemaro.bench.monitor import Monitor, discover
from shalemaro.bench.summary import summarise
from shalemaro.bench.timing import append_row, step
from shalemaro.bench.trials import (
    BAD,
    GOOD,
    UNKNOWN_TYPE,
    Trial,
    log_trial,
)

RAPL_MAX_UJ = 1_000_000


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def fake_root(tmp_path: Path) -> Path:
    root = tmp_path / "root"
    rapl = root / "sys/class/powercap/intel-rapl:0"
    write(rapl / "name", "package-0\n")
    write(rapl / "max_energy_range_uj", f"{RAPL_MAX_UJ}\n")
    write(rapl / "energy_uj", "900000\n")
    hwmon = root / "sys/class/hwmon/hwmon0"
    write(hwmon / "name", "coretemp\n")
    write(hwmon / "temp1_input", "45000\n")
    write(hwmon / "temp1_label", "Package id 0\n")
    write(root / "sys/class/drm/card0/gt_cur_freq_mhz", "1200\n")
    write(root / "sys/class/accel/accel0/device/npu_busy_time_us", "0\n")
    write(
        root / "sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq",
        "2000000\n",
    )
    write(root / "proc/stat", "cpu 100 0 100 800 0 0 0 0 0 0\n")
    write(root / "proc/meminfo", "MemTotal: 1000 kB\nMemAvailable: 250 kB\n")
    return root


def test_monitor_reads_every_source_and_unwraps_rapl(tmp_path: Path) -> None:
    root = fake_root(tmp_path)
    sources = discover(root)
    clock = iter([0.0, 1.0])
    monitor = Monitor(sources, root)

    first = monitor.sample(now=lambda: next(clock))
    write(root / "sys/class/powercap/intel-rapl:0/energy_uj", "100000\n")
    write(root / "sys/class/accel/accel0/device/npu_busy_time_us", "500000\n")
    write(root / "proc/stat", "cpu 150 0 150 900 0 0 0 0 0 0\n")
    second = monitor.sample(now=lambda: next(clock))

    assert set(second) <= set(monitor.columns())
    assert first["energy_j_package-0"] == 0
    # Counter wrapped from 0.9 J to 0.1 J: 0.2 J used in one second.
    assert second["energy_j_package-0"] == pytest.approx(0.2)
    assert second["power_w_package-0"] == pytest.approx(0.2)
    assert second["temp_c_coretemp_package_id_0"] == pytest.approx(45.0)
    assert second["cpu_util_pct"] == pytest.approx(50.0)
    assert second["mem_used_pct"] == pytest.approx(75.0)
    assert second["cpu_freq_mhz"] == pytest.approx(2000.0)
    assert second["gpu_freq_mhz_card0"] == 1200
    assert second["npu_busy_pct_accel0"] == pytest.approx(50.0)


def test_monitor_skips_missing_sources(tmp_path: Path) -> None:
    sources = discover(tmp_path)
    assert Monitor(sources, tmp_path).columns() == ["time_utc"]


def test_summary_computes_block_kpis(tmp_path: Path) -> None:
    start = datetime(2026, 12, 5, 14, 0, tzinfo=UTC)
    cases = [
        (GOOD, GOOD, "", ""),
        (GOOD, BAD, "", ""),
        (BAD, BAD, "crack", "crack"),
        (BAD, GOOD, "missing_stud", "crack"),
        (BAD, BAD, "chip", UNKNOWN_TYPE),
    ]
    for i, (truth, bowl, true_type, predicted_type) in enumerate(cases):
        t0 = start + timedelta(seconds=10 * i)
        log_trial(
            Trial(
                layout="nominal",
                truth=truth,
                verdict=bowl,
                bowl=bowl,
                grasp_attempts=1,
                start_utc=t0,
                end_utc=t0 + timedelta(seconds=8),
                true_type=true_type,
                predicted_type=predicted_type,
            ),
            out_dir=tmp_path,
        )
    write(
        tmp_path / "monitor-a.csv",
        "time_utc,energy_j_package-0,power_w_package-0,temp_c_cpu\n"
        f"{start.isoformat()},100,,50\n"
        f"{(start + timedelta(seconds=50)).isoformat()},600,10,70\n",
    )
    with step("anomaly", device="NPU", precision="FP16", out_dir=tmp_path):
        pass

    s = summarise(tmp_path, since=None, until=None)

    assert s.blocks == len(cases)
    assert s.escape_rate_pct == pytest.approx(100.0 / 3)
    assert s.type_accuracy_pct == pytest.approx(100.0 / 3)
    assert s.defect_pareto == [("crack", 2), (UNKNOWN_TYPE, 1)]
    assert s.overkill_rate_pct == pytest.approx(50.0)
    assert s.cycle_time_s == (8.0, 8.0)
    assert s.energy_per_block_j == pytest.approx(100.0)
    assert s.peak_temp_c == {"cpu": 70.0}
    assert ("anomaly", "NPU", "FP16") in s.latency_ms


def test_trial_rejects_unknown_labels(tmp_path: Path) -> None:
    now = datetime.now(UTC)
    with pytest.raises(ValueError, match="truth"):
        log_trial(Trial("nominal", "ok", GOOD, GOOD, 1, now, now), tmp_path)


def test_append_row_keeps_rows_with_old_columns(tmp_path: Path) -> None:
    path = tmp_path / "trials.csv"
    write(path, "a,b\n1,2\n")

    append_row(path, ["a", "b", "c"], {"a": 3, "b": 4, "c": 5})

    assert path.read_text().splitlines() == ["a,b,c", "3,4,5"]
    renamed = [p for p in tmp_path.glob("trials-*.csv")]
    assert len(renamed) == 1
    assert renamed[0].read_text() == "a,b\n1,2\n"
