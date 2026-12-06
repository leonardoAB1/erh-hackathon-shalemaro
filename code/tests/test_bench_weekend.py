import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from shalemaro.bench.weekend import (
    CACHE_FILE,
    INFERENCE_LOG,
    MONITOR,
    RECORDING_EVENTS,
    STUDIO_DB,
    TJMAX_C,
    MonitorBuckets,
    WeekendCache,
    build,
    empty,
)
from shalemaro.hmi.fake_weekend import write_fake_weekend

SAT = datetime(2026, 12, 5, 22, 58, tzinfo=UTC)
"""23:58 in Zurich: two minutes before the day ends there."""
HEADER = (
    "time_utc,energy_j_package-0,power_w_package-0,"
    "temp_c_coretemp_package_id_0,cpu_util_pct,gpu_freq_mhz_card1,"
    "npu_busy_pct_accel0"
)
ROWS = 240
"""Four minutes at 1 Hz: two on Saturday, two on Sunday."""
POWER_W = 10.0
TEMP_C = 70.0
J_PER_KWH = 3.6e6


def stamp(t: datetime) -> str:
    return t.isoformat(timespec="milliseconds")


def monitor_rows(count: int, start: datetime = SAT) -> list[str]:
    return [
        f"{stamp(start + timedelta(seconds=i))},,{POWER_W},"
        f"{TEMP_C + (i % 60) / 10},{i % 60},900,{50 if i >= 120 else 0}"
        for i in range(count)
    ]


def write(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", newline="\n")


def event(t: datetime, recording: bool, done: int, error: str = "") -> str:
    return json.dumps(
        {
            "wall_ns": int(t.timestamp() * 1e9),
            "is_recording": recording,
            "episodes_recorded": done,
            "error": error or None,
            "dataset": "pick-demos",
        }
    )


@pytest.fixture
def root(tmp_path: Path) -> Path:
    write(tmp_path / MONITOR / "monitor-a.csv", [HEADER, *monitor_rows(ROWS)])
    t = SAT
    write(
        tmp_path / RECORDING_EVENTS,
        [
            event(t, True, 0),
            event(t + timedelta(seconds=30), False, 1),
            event(t + timedelta(seconds=40), True, 1),
            event(t + timedelta(seconds=50), False, 1, "camera stopped"),
            event(t + timedelta(minutes=3), True, 1),
            event(t + timedelta(minutes=3, seconds=30), False, 2),
        ],
    )
    return tmp_path


def window(data: dict, key: str) -> dict:
    return next(w for w in data["windows"] if w["key"] == key)


def test_monitor_downsampled_to_minutes(root: Path) -> None:
    data = build(root)
    series = data["series"]
    assert len(series["t"]) == ROWS // 60
    assert series["t"][1] - series["t"][0] == 60
    assert series["power_w"]["mean"] == [POWER_W] * 4
    temp = series["temp_c"]
    assert temp["min"][0] == TEMP_C
    assert temp["max"][0] == pytest.approx(TEMP_C + 5.9)
    expected_kwh = POWER_W * (ROWS - 1) / J_PER_KWH
    assert series["kwh"][-1] == pytest.approx(expected_kwh, abs=1e-4)


def test_incremental_read_only_parses_new_rows(root: Path) -> None:
    buckets = MonitorBuckets()
    folder = root / MONITOR
    buckets.update(folder)
    count = sum(b[0][1] for b in buckets.buckets.values())
    with (folder / "monitor-a.csv").open("a", newline="\n") as handle:
        later = SAT + timedelta(seconds=ROWS)
        handle.write("\n".join(monitor_rows(60, later)) + "\n")
        handle.write(f"{stamp(later)},,1")  # a row still being written
    buckets.update(folder)
    assert sum(b[0][1] for b in buckets.buckets.values()) == count + 60


def test_phases_and_story_per_day(root: Path) -> None:
    data = build(root)
    recording = [p for p in data["phases"] if p["kind"] == "recording"]
    assert len(recording) == 1  # the episodes are close: one session
    assert recording[0]["count"] == 2  # the discarded one does not count
    sat, sun = window(data, "2026-12-05"), window(data, "2026-12-06")
    assert sat["story"]["episodes"] == 1
    assert sun["story"]["episodes"] == 1
    assert window(data, "weekend")["story"]["episodes"] == 2
    assert sat["kpis"]["npu_busy_pct"] == 0
    assert sun["kpis"]["npu_busy_pct"] == 50
    assert sat["title"] == "Sat 5 Dec"
    zurich_midnight = datetime(2026, 12, 5, 23, 0, tzinfo=UTC).timestamp()
    assert sat["end"] == sun["start"] == zurich_midnight
    assert data["timezone"] == "Europe/Zurich"


def test_scorecard_from_logs(root: Path) -> None:
    whole = window(build(root), "weekend")
    kpis = whole["kpis"]
    assert kpis["power_w"] == POWER_W
    assert kpis["thermal_headroom_c"] == pytest.approx(
        TJMAX_C - TEMP_C - 2.95, abs=0.01
    )
    assert kpis["success_pct"] is None
    card = whole["scorecard"]
    task = next(c for c in card["criteria"] if c["criterion"] == "task")
    assert task["score"] is None
    assert card["total"] is not None


def test_missing_sources_give_empty_sections(tmp_path: Path) -> None:
    data = build(tmp_path)
    assert data["series"] == {"t": [], "kwh": []}
    assert data["phases"] == data["models"] == data["anomaly"] == []
    assert [w["key"] for w in data["windows"]] == ["weekend"]
    assert data["windows"][0]["scorecard"]["total"] is None
    assert empty()["schema"] == data["schema"]


def test_broken_sources_do_not_raise(root: Path) -> None:
    write(root / INFERENCE_LOG, ["not json", "{}", '{"record": 3}'])
    (root / STUDIO_DB).parent.mkdir(parents=True)
    (root / STUDIO_DB).write_bytes(b"not a database")
    write(root / MONITOR / "cycles.csv", ["start_utc,end_utc", "x,y"])
    write(root / "runs" / "results.csv", ["camera,image_AUROC", "a,"])
    data = build(root)
    assert data["anomaly"] == []


def test_training_jobs_and_models_from_studio(root: Path) -> None:
    db_path = root / STUDIO_DB
    db_path.parent.mkdir(parents=True)
    db = sqlite3.connect(db_path)
    db.execute("create table models (id, name, policy, created_at)")
    db.execute(
        "create table jobs (id, type, status, start_time, end_time, payload)"
    )
    db.execute(
        "insert into models values ('m1', 'ACT', 'act', '2026-12-06 00:01')"
    )
    payload = json.dumps({"model_name": "ACT", "remote_job_id": {"x": 1}})
    db.execute(
        "insert into jobs values ('j1', 'training', 'completed',"
        " '2026-12-05 21:00:00', '2026-12-05 23:00:00', ?)",
        (payload,),
    )
    db.commit()
    db.close()
    metrics = root / "studio" / "models" / "m1" / "version_0" / "metrics.csv"
    write(metrics, ["epoch,step,train/loss,val/loss", "0,1,2.0,", "0,1,,3"])
    copy = root / "modal-models" / "act" / "version_0" / "metrics.csv"
    write(copy, metrics.read_text().splitlines())
    data = build(root)
    cloud = [p for p in data["phases"] if p["kind"] == "cloud"]
    assert cloud[0]["label"] == "ACT"
    assert not [p for p in data["phases"] if p["kind"] == "training"]
    assert len(data["models"]) == 1  # the cloud copy is the same model
    assert data["models"][0]["train"] == [[1, 2.0]]
    assert window(data, "2026-12-06")["story"]["models_trained"] == 1
    sat = window(data, "2026-12-05")["story"]
    assert sat["training_hours_cloud"] == 2.0


def test_cache_rebuilds_only_on_change(root: Path) -> None:
    now = [0.0]
    cache = WeekendCache(root, min_interval_s=60, clock=lambda: now[0])
    first = cache.get()
    assert (root / MONITOR / CACHE_FILE).is_file()
    now[0] = 30
    write(root / MONITOR / "monitor-b.csv", [HEADER, *monitor_rows(60)])
    assert cache.get() == first  # too soon
    now[0] = 90
    cache.get()
    assert cache.builds == 2
    now[0] = 200
    cache.get()
    assert cache.builds == 2  # nothing changed
    again = WeekendCache(root)
    again.get()
    assert again.builds == 0  # loaded from the file


def test_fake_weekend_has_every_section(tmp_path: Path) -> None:
    write_fake_weekend(tmp_path, seed=1)
    data = build(tmp_path)
    kinds = {p["kind"] for p in data["phases"]}
    assert kinds == {"recording", "training", "cloud", "policy", "loop"}
    assert [w["title"] for w in data["windows"]] == [
        "Weekend",
        "Sat 5 Dec",
        "Sun 6 Dec",
    ]
    assert data["models"] and data["anomaly"] and data["latency"]
    whole = window(data, "weekend")
    assert whole["kpis"]["success_pct"] is not None
    assert whole["story"]["energy_kwh"] > 0


def write_run(root: Path, name: str, errors: list[float], kept: bool) -> Path:
    rows = ["epoch,step,train/loss,val/action_error"]
    rows += [f"{i},{(i + 1) * 100},1.0,{e}" for i, e in enumerate(errors)]
    metrics = root / "modal-models" / name / "version_0" / "metrics.csv"
    write(metrics, rows)
    if kept:
        (metrics.parents[1] / "model.ckpt").write_bytes(b"")
    return metrics


def test_modal_script_runs(root: Path) -> None:
    import os

    metrics = write_run(root, "ft", [7.0, 5.0, 6.0], kept=True)
    dropped = write_run(root, "dropped", [8.0], kept=False)
    os.utime(dropped, (SAT.timestamp(), SAT.timestamp()))
    stop = datetime(2026, 12, 6, 10, 0, tzinfo=UTC)
    os.utime(metrics, (stop.timestamp() + 60, stop.timestamp() + 60))
    apps = [
        {"created_at": "2026-12-06 09:00:00+00:00", "stopped_at": str(stop)},
        {"created_at": "2026-12-05 09:00:00+00:00", "stopped_at": None},
    ]
    write(root / MONITOR / "modal_apps.json", [json.dumps(apps)])
    modal = build(root)["modal"]
    runs = {r["name"]: r for r in modal["runs"]}
    ft = runs["ft"]
    assert ft["measured"] and ft["wall_h"] == 1.0
    assert ft["cost_usd"] == 4.0
    assert ft["best_action_error"] == 5.0 and ft["best_epoch"] == 1
    assert ft["outcome"] == "model kept"
    assert runs["dropped"]["outcome"] == "cancelled"
    assert not runs["dropped"]["measured"]  # estimated from its steps
    cloud = [p for p in build(root)["phases"] if p["kind"] == "cloud"]
    assert {p["label"] for p in cloud} == {"ft", "dropped"}
    assert modal["helped"]["deployed_ms"] == 78


def test_modal_improvement_over_act(root: Path) -> None:
    db_path = root / STUDIO_DB
    db_path.parent.mkdir(parents=True)
    db = sqlite3.connect(db_path)
    db.execute(
        "create table models (id, name, policy, created_at, train_job_id)"
    )
    db.execute(
        "create table jobs (id, type, status, start_time, end_time, payload)"
    )
    db.execute(
        "insert into models values ('a1', 'ACT', 'act', '2026-12-06', 'j1')"
    )
    db.execute(
        "insert into jobs values ('j1', 'training', 'completed',"
        " '2026-12-05 20:00:00', '2026-12-05 22:00:00', ?)",
        (
            json.dumps(
                {"model_name": "ACT", "policy": "act", "remote_job_id": 1}
            ),
        ),
    )
    db.commit()
    db.close()
    write(
        root / "studio" / "models" / "a1" / "version_0" / "metrics.csv",
        ["epoch,step,val/action_error", "0,10,10.0", "1,20,8.0"],
    )
    write_run(root, "smolvla-ft", [6.0, 4.0], kept=True)
    modal = build(root)["modal"]
    assert modal["baseline"]["best_action_error"] == 8.0
    helped = modal["helped"]
    assert helped["best_run"] == "smolvla-ft"
    assert helped["improvement_pct"] == 50
    act = next(r for r in modal["runs"] if r["name"] == "ACT")
    assert act["wall_h"] == 2.0 and act["source"] == "studio"


def test_modal_collect_saves_the_app_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    from shalemaro.bench import modal_runs

    def fake_run(cmd: list[str], **_kwargs: object) -> object:
        assert cmd[1:] == ["-m", "modal", "app", "list", "--json"]
        return subprocess.CompletedProcess(cmd, 0, '[{"app_id": "a"}]', "")

    monkeypatch.setattr(modal_runs.subprocess, "run", fake_run)
    out = tmp_path / "modal_apps.json"
    assert modal_runs.collect("python", out) == 1
    assert json.loads(out.read_text()) == [{"app_id": "a"}]
