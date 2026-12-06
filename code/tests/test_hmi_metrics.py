from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from shalemaro.config import load
from shalemaro.contracts import Metrics, ModelView
from shalemaro.fsm import RunState
from shalemaro.hmi.fake import build_fake
from shalemaro.hmi.metrics import TJMAX_C, MetricsSource, finish, tail_rows
from shalemaro.perception.cameras import (
    FakeCamera,
    add_overlay,
    apply_overlays,
    clear_overlays,
)

NOW = datetime(2026, 12, 5, 14, 0, 0, tzinfo=UTC)
MONITOR_HEADER = (
    "time_utc,energy_j_package-0,power_w_package-0,"
    "temp_c_coretemp_package_id_0,temp_c_nvme_composite,cpu_util_pct,"
    "mem_used_pct,cpu_freq_mhz,gpu_freq_mhz_card1,npu_busy_pct_accel0"
)
POWERS = (20.0, 30.0)
STEP_MS = (10.0, 20.0, 30.0, 40.0)
CYCLE_S = (10.0, 20.0)
MAX_TICKS = 20000


def write(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", newline="\n")


def stamp(t: datetime) -> str:
    return t.isoformat(timespec="milliseconds")


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    rows = [
        f"{stamp(NOW - timedelta(seconds=1 - i))},{i},{p},70.0,40.0,"
        f"25.0,50.0,2000,900,12.5"
        for i, p in enumerate(POWERS)
    ]
    write(tmp_path / "monitor-20261205T130000Z.csv", [MONITOR_HEADER, *rows])
    steps = ["time_utc,model,device,precision,duration_ms"] + [
        f"{stamp(NOW)},patchcore,NPU,FP16,{ms}" for ms in STEP_MS
    ]
    write(tmp_path / "steps.csv", steps)
    cycles = [
        "start_utc,end_utc,cycle,pick_strategy,place_strategy,"
        "fallbacks,duration_s",
        f"{stamp(NOW - timedelta(seconds=40))},"
        f"{stamp(NOW - timedelta(seconds=30))},1,learned,ik,1,{CYCLE_S[0]}",
        f"{stamp(NOW - timedelta(seconds=30))},"
        f"{stamp(NOW - timedelta(seconds=10))},2,learned,learned,0,"
        f"{CYCLE_S[1]}",
    ]
    write(tmp_path / "cycles.csv", cycles)
    return tmp_path


def source(folder: Path) -> MetricsSource:
    return MetricsSource(folder, clock=lambda: NOW, with_software=False)


def test_monitor_columns(folder: Path) -> None:
    metrics = source(folder).read()
    assert metrics.power_w == POWERS[-1]
    assert metrics.cpu_pct == 25.0
    assert metrics.gpu_freq_mhz == 900.0
    assert metrics.npu_pct == 12.5
    assert metrics.temps_c == {"cpu_package": 70.0, "max": 70.0}


def test_model_latency(folder: Path) -> None:
    (model,) = source(folder).read().models
    assert (model.model, model.device, model.precision) == (
        "patchcore",
        "NPU",
        "FP16",
    )
    assert model.count == len(STEP_MS)
    assert model.last_ms == STEP_MS[-1]
    assert model.p50_ms == pytest.approx(25.0)
    assert STEP_MS[-2] < model.p95_ms <= STEP_MS[-1]


def test_cycles_and_energy(folder: Path) -> None:
    metrics = source(folder).read()
    assert metrics.cycle_p50_s == pytest.approx(15.0)
    assert metrics.blocks_per_min == pytest.approx(2 * 60 / 30)
    assert metrics.fallback_rate == {"any": 0.5, "pick": 0.0, "place": 0.5}
    mean_power = sum(POWERS) / len(POWERS)
    mean_cycle = sum(CYCLE_S) / len(CYCLE_S)
    assert metrics.energy_per_block_j == pytest.approx(mean_power * mean_cycle)


def test_stale_monitor_is_not_live(folder: Path) -> None:
    later = MetricsSource(
        folder, clock=lambda: NOW + timedelta(minutes=5), with_software=False
    )
    metrics = later.read()
    assert metrics.power_w is None
    assert metrics.energy_per_block_j is None
    assert metrics.cycle_p50_s is not None


def test_missing_files(tmp_path: Path) -> None:
    metrics = source(tmp_path).read()
    assert metrics.power_w is None
    assert metrics.models == []
    assert metrics.cycle_p50_s is None
    assert metrics.success_rate is None


def test_tail_skips_partial_first_line(tmp_path: Path) -> None:
    path = tmp_path / "x.csv"
    write(path, ["a,b"] + [f"{i},{i * 2}" for i in range(1000)])
    rows = tail_rows(path, 50)
    assert rows[-1] == {"a": "999", "b": "1998"}
    assert all(set(r) == {"a", "b"} and r["b"] for r in rows)


def test_fake_camera_moves() -> None:
    t = [0.0]
    camera = FakeCamera("gripper", clock=lambda: t[0])
    first = camera.latest()
    t[0] = 1.0
    assert first.shape == (600, 800, 3)
    assert not np.array_equal(first, camera.latest())


def test_overlay_registry() -> None:
    clear_overlays()

    def mark(frame: np.ndarray) -> np.ndarray:
        frame[0, 0] = 255
        return frame

    add_overlay("inspect", mark)
    frame = np.zeros((4, 4, 3), np.uint8)
    assert apply_overlays("inspect", frame)[0, 0, 0] == 255
    assert apply_overlays("overhead", np.zeros((4, 4, 3), np.uint8)).max() == 0
    clear_overlays()


def test_fake_run_empties_the_pick_area(tmp_path: Path) -> None:
    orchestrator, cell, metrics = build_fake(load(), tmp_path, seed=3)
    ok, why = orchestrator.command("start")
    assert ok, why
    for _ in range(MAX_TICKS):
        orchestrator.tick()
        if orchestrator.run_state is not RunState.RUNNING:
            break
    assert orchestrator.run_state is RunState.IDLE
    assert orchestrator.cause == "Pick area empty"
    assert sum(orchestrator.counts.values()) == cell.blocks
    read = metrics.read()
    assert read.cycle_p50_s is not None
    assert any(m.model == "patchcore" for m in read.models)


TRIALS_HEADER = (
    "layout,truth,verdict,bowl,grasp_attempts,start_utc,end_utc,"
    "true_type,predicted_type,note"
)


def trial(i: int, truth: str, verdict: str, *types: str) -> str:
    true_type, predicted, note = (*types, "", "", "")[:3]
    t = stamp(NOW + timedelta(seconds=i))
    return (
        f"station,{truth},{verdict},{verdict},1,{t},{t},"
        f"{true_type},{predicted},{note}"
    )


def test_trial_rates(folder: Path) -> None:
    write(
        folder / "trials.csv",
        [
            TRIALS_HEADER,
            trial(0, "bad", "bad", "crack", "crack"),
            trial(1, "bad", "good", "chip", "crack"),
            trial(2, "bad", "bad", "chip", "chip"),
            trial(3, "bad", "bad"),
            trial(4, "good", "good"),
            trial(5, "good", "bad"),
        ],
    )
    metrics = source(folder).read()
    assert metrics.trials == 6
    assert metrics.success_rate == pytest.approx(4 / 6)
    assert metrics.escape_rate == pytest.approx(1 / 4)
    assert metrics.overkill_rate == pytest.approx(1 / 2)
    assert metrics.type_accuracy == pytest.approx(2 / 3)


def test_operator_truth_replaces_the_batch_truth(folder: Path) -> None:
    write(
        folder / "trials.csv",
        [
            TRIALS_HEADER,
            trial(0, "bad", "good"),
            trial(0, "good", "good", "", "", "operator"),
        ],
    )
    metrics = source(folder).read()
    assert metrics.trials == 1
    assert metrics.success_rate == 1.0
    assert metrics.escape_rate is None


def test_steps_and_thermal_kpis(folder: Path) -> None:
    with (folder / "steps.csv").open("a", newline="\n") as handle:
        for ms in STEP_MS:
            handle.write(f"{stamp(NOW)},inspect,CPU,,{ms}\n")
    metrics = source(folder).read()
    assert metrics.detect_p50_ms == pytest.approx(25.0)
    assert metrics.thermal_headroom_c == pytest.approx(TJMAX_C - 70.0)
    card = metrics.scorecard
    assert card is not None
    assert card.measured > 0


def test_first_grasp_rate(folder: Path) -> None:
    rows = ["start_utc,end_utc,cycle,grasp_attempts,fallbacks,duration_s"]
    for i, attempts in enumerate((1, 1, 2, 0)):
        start = stamp(NOW + timedelta(seconds=10 * i))
        end = stamp(NOW + timedelta(seconds=10 * i + 9))
        rows.append(f"{start},{end},{i},{attempts},0,9")
    write(folder / "cycles.csv", rows)
    assert source(folder).read().first_grasp_rate == pytest.approx(2 / 3)


def test_model_shares() -> None:
    metrics = Metrics()
    views = [
        ModelView("anomaly", "patchcore", "NPU", "openvino", True),
        ModelView("pick", "act", "GPU", "studio", True),
        ModelView("place_good", "ik", "CPU", "ik", True),
        ModelView("place_bad", "act_bad", "CPU", "studio", False),
    ]
    finish(metrics, views)
    assert metrics.accel_share == pytest.approx(2 / 3)
    assert metrics.openvino_share == pytest.approx(1 / 3)
    assert metrics.scorecard is not None
