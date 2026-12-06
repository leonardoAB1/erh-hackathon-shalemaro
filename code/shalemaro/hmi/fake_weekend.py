"""A synthetic hackathon weekend for fake mode's Weekend view.

``write_fake_weekend`` writes the same files the station logs (monitor CSV,
recording events, Studio's database and logs, training metrics, Anomalib
results, cycles, trials and steps) under a data root, so the view runs
through the real ``bench/weekend.py`` parser.
"""

import csv
import json
import math
import os
import random
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from shalemaro.bench.modal_runs import ACTION_ERROR
from shalemaro.bench.trials import BAD, GOOD
from shalemaro.bench.weekend import (
    INFERENCE_LOG,
    JOB_LOGS,
    MODAL_APPS_FILE,
    MONITOR,
    RECORDING_EVENTS,
    STUDIO_DB,
)

START = datetime(2026, 12, 5, 9, 0, tzinfo=UTC)
END = datetime(2026, 12, 6, 14, 0, tzinfo=UTC)
SAMPLE_S = 10
"""Monitor period; the station logs at 1 Hz, this keeps the file small."""
IDLE_W = 6.0
NIGHT_W = 3.5
RECORD_W = 14.0
TRAIN_W = 38.0
POLICY_W = 24.0
LOOP_W = 17.0
AMBIENT_C = 38.0
C_PER_W = 1.35
GPU_IDLE_MHZ = 900
GPU_BUSY_MHZ = 1850
LOOP_NPU_PCT = 32.0
NOISE = 0.08
TEMP_FOLLOW = 0.3
"""Share of the gap to the steady temperature closed per sample."""
TEMP_JITTER_C = 1.0
PLATFORM_PER_PACKAGE = 1.8
PLATFORM_BASE_W = 6.0
CPU_PCT_PER_W = 2.2
CPU_JITTER_PCT = 5.0
MEM_BASE_PCT = 30.0
MEM_PCT_PER_W = 0.5
MAX_PCT = 100.0
LOSS_EPOCHS = 12.0
"""Epochs for the loss to fall by e."""
LOSS_FLOOR = 0.08
VAL_EVERY = 6
VAL_OVER_TRAIN = 1.2
FIRST_GRASP = 0.8
GOOD_SHARE = 0.6
DETECT_SPREAD = (-0.2, 0.4)
CYCLE_PAUSE_S = (2.0, 8.0)
AUROC_SPREAD = (-0.12, 0.08)
F1 = 0.8
EPISODE_S = 40
EPISODE_GAP_S = 25
CYCLE_S = (18.0, 30.0)
SUCCESS = 0.9
STEPS_EPOCHS = 60
BRICKS = ("blue_short", "green_long", "red_short", "yellow_short")
CAMERAS = ("gripper", "inspect_camera")
ANOMALY_MODELS = {"patchcore": 0.9, "anomalydino": 0.94}
DETECT_MS = {"NPU": 22.0, "GPU": 15.0, "CPU": 64.0}
RECORDINGS = (
    ("pick-demos", START + timedelta(hours=1), 40),
    ("lego-t1-dataset", START + timedelta(hours=5), 20),
    ("pose-estimation", START + timedelta(hours=23), 12),
)


@dataclass
class Job:
    name: str
    policy: str
    start: datetime
    hours: float
    cloud: bool
    loss0: float
    error0: float
    """Validation action error at the first epoch."""


JOBS = (
    Job("ACT", "act", START + timedelta(hours=6.5), 1.5, False, 5.0, 10.0),
    Job("SmolVLA", "smolvla", START + timedelta(hours=8.5), 6, True, 0.2, 7.0),
    Job("smolvla-ft", "smolvla", START + timedelta(hours=18), 3, True, 0.15, 6),
)
SCRIPT_RUN = Job(
    "smolvla-ft2", "smolvla", START + timedelta(hours=21), 2.0, True, 0.1, 5
)
SCRIPT_EPOCHS = 30
STEPS_PER_EPOCH = 50
ERROR_EPOCHS = 10.0
ERROR_FLOOR = 0.7
POLICY_RUNS = tuple(
    START + timedelta(hours=24, minutes=12 * i) for i in range(6)
)
POLICY_RUN_S = 480
LOOP_START = START + timedelta(hours=26, minutes=30)
LOOP_END = END - timedelta(minutes=10)


def _iso(t: datetime) -> str:
    return t.isoformat(timespec="milliseconds")


def _busy(t: datetime) -> tuple[float, int, float]:
    """Package watts, GPU MHz and NPU busy percent at time ``t``."""
    watts = NIGHT_W if 1 <= t.hour < 7 else IDLE_W
    gpu, npu = GPU_IDLE_MHZ, 0.0
    for _name, begin, count in RECORDINGS:
        span = timedelta(seconds=count * (EPISODE_S + EPISODE_GAP_S))
        if begin <= t < begin + span:
            watts = RECORD_W
    for job in JOBS:
        if job.start <= t < job.start + timedelta(hours=job.hours):
            watts = max(watts, IDLE_W + 2 if job.cloud else TRAIN_W)
            if not job.cloud:
                gpu = GPU_BUSY_MHZ
    for begin in POLICY_RUNS:
        if begin <= t < begin + timedelta(seconds=POLICY_RUN_S):
            watts, gpu = POLICY_W, GPU_BUSY_MHZ
    if LOOP_START <= t < LOOP_END:
        watts, npu = LOOP_W, LOOP_NPU_PCT
    return watts, gpu, npu


def _monitor(folder: Path, rng: random.Random) -> None:
    columns = [
        "time_utc",
        "energy_j_package-0",
        "power_w_package-0",
        "power_w_psys",
        "temp_c_coretemp_package_id_0",
        "cpu_util_pct",
        "mem_used_pct",
        "gpu_freq_mhz_card1",
        "npu_busy_pct_accel0",
    ]
    name = f"monitor-{START:%Y%m%dT%H%M%SZ}.csv"
    energy = 0.0
    temp = AMBIENT_C
    with (folder / name).open("w", newline="\n") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        t = START
        while t < END:
            watts, gpu, npu = _busy(t)
            watts *= 1 + rng.uniform(-NOISE, NOISE)
            energy += watts * SAMPLE_S
            target = AMBIENT_C + C_PER_W * watts
            temp += (target - temp) * TEMP_FOLLOW
            temp += rng.uniform(-TEMP_JITTER_C, TEMP_JITTER_C)
            writer.writerow(
                [
                    _iso(t),
                    round(energy, 1),
                    round(watts, 2),
                    round(watts * PLATFORM_PER_PACKAGE + PLATFORM_BASE_W, 2),
                    round(temp, 1),
                    round(
                        min(
                            MAX_PCT,
                            watts * CPU_PCT_PER_W
                            + rng.uniform(0, CPU_JITTER_PCT),
                        ),
                        1,
                    ),
                    round(MEM_BASE_PCT + watts * MEM_PCT_PER_W, 1),
                    gpu,
                    round(npu * (1 + rng.uniform(-NOISE, NOISE)), 1),
                ]
            )
            t += timedelta(seconds=SAMPLE_S)


def _recordings(root: Path) -> None:
    path = root / RECORDING_EVENTS
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="\n") as handle:
        for dataset, begin, count in RECORDINGS:
            t = begin
            for n in range(count):
                for recording, done in ((True, n), (False, n + 1)):
                    item = {
                        "wall_ns": int(t.timestamp() * 1e9),
                        "is_recording": recording,
                        "episodes_recorded": done,
                        "error": None,
                        "dataset": dataset,
                    }
                    handle.write(json.dumps(item) + "\n")
                    t += timedelta(seconds=EPISODE_S if recording else 0)
                t += timedelta(seconds=EPISODE_GAP_S)


def _record(t: datetime, message: str) -> str:
    record = {"time": {"timestamp": t.timestamp()}, "message": message}
    return json.dumps({"text": message, "record": record}) + "\n"


def _studio(root: Path, rng: random.Random) -> dict[str, str]:
    db_path = root / STUDIO_DB
    db_path.parent.mkdir(parents=True, exist_ok=True)
    (root / JOB_LOGS).mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(db_path)
    db.execute(
        "create table models (id text, name text, policy text,"
        " created_at text, train_job_id text)"
    )
    db.execute(
        "create table jobs (id text, type text, status text,"
        " start_time text, end_time text, payload text)"
    )
    ids = {}
    for job in JOBS:
        model_id = str(uuid.UUID(int=rng.getrandbits(128)))
        job_id = str(uuid.UUID(int=rng.getrandbits(128)))
        ids[job.name] = model_id
        end = job.start + timedelta(hours=job.hours)
        payload = {
            "model_name": job.name,
            "policy": job.policy,
            "remote_job_id": {"type": "modal"} if job.cloud else None,
        }
        db.execute(
            "insert into models values (?, ?, ?, ?, ?)",
            (
                model_id,
                job.name,
                job.policy,
                f"{end:%Y-%m-%d %H:%M:%S}",
                job_id,
            ),
        )
        db.execute(
            "insert into jobs values (?, 'training', 'completed', ?, ?, ?)",
            (
                job_id,
                f"{job.start:%Y-%m-%d %H:%M:%S.%f}",
                f"{end:%Y-%m-%d %H:%M:%S.%f}",
                json.dumps(payload),
            ),
        )
        _metrics(root, model_id, job, rng)
    db.commit()
    db.close()
    return ids


def _metrics(root: Path, model_id: str, job: Job, rng: random.Random) -> None:
    folder = root / "studio" / "models" / model_id / "version_0"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "metrics.csv").open("w", newline="\n") as handle:
        _curve_rows(csv.writer(handle), job, STEPS_EPOCHS, rng)


def _curve_rows(writer: Any, job: Job, epochs: int, rng: random.Random) -> None:
    writer.writerow(["epoch", "step", "train/loss", "val/loss", ACTION_ERROR])
    for epoch in range(epochs):
        step = (epoch + 1) * STEPS_PER_EPOCH
        loss = job.loss0 * (math.exp(-epoch / LOSS_EPOCHS) + LOSS_FLOOR)
        loss *= 1 + rng.uniform(-NOISE, NOISE)
        writer.writerow([epoch, step, round(loss, 5), "", ""])
        if epoch % VAL_EVERY == VAL_EVERY - 1:
            val = round(loss * VAL_OVER_TRAIN, 5)
            fall = math.exp(-epoch / ERROR_EPOCHS)
            error = job.error0 * (ERROR_FLOOR + (1 - ERROR_FLOOR) * fall)
            error *= 1 + rng.uniform(-NOISE, NOISE) / 2
            writer.writerow([epoch, step, "", val, round(error, 3)])


def _script_run(root: Path, rng: random.Random) -> None:
    """A run of our Modal script, downloaded, with its app in the list."""
    folder = root / "modal-models" / SCRIPT_RUN.name
    (folder / "version_0").mkdir(parents=True, exist_ok=True)
    (folder / "model.ckpt").write_bytes(b"")
    metrics = folder / "version_0" / "metrics.csv"
    with metrics.open("w", newline="\n") as handle:
        _curve_rows(csv.writer(handle), SCRIPT_RUN, SCRIPT_EPOCHS, rng)
    end = SCRIPT_RUN.start + timedelta(hours=SCRIPT_RUN.hours)
    downloaded = (end + timedelta(minutes=5)).timestamp()
    os.utime(metrics, (downloaded, downloaded))
    apps = [
        {
            "app_id": "ap-fake",
            "description": "shalemaro-finetune",
            "state": "stopped",
            "created_at": str(SCRIPT_RUN.start),
            "stopped_at": str(end),
        }
    ]
    path = root / MONITOR / MODAL_APPS_FILE
    path.write_text(json.dumps(apps, indent=1) + "\n", newline="\n")


def _inference(root: Path, ids: dict[str, str]) -> None:
    path = root / INFERENCE_LOG
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(ids)
    with path.open("w", newline="\n") as handle:
        for i, begin in enumerate(POLICY_RUNS):
            model_id = ids[names[i % len(names)]]
            handle.write(
                _record(begin, f"Starting worker ModelWorker-{model_id}")
            )
            handle.write(
                _record(
                    begin + timedelta(seconds=1),
                    "Loaded manifest: policy=act, backend=openvino, device=GPU",
                )
            )
            handle.write(
                _record(
                    begin + timedelta(seconds=POLICY_RUN_S),
                    f"Stopped worker ModelWorker-{model_id}",
                )
            )


def _loop(folder: Path, rng: random.Random) -> None:
    cycles = folder / "cycles.csv"
    trials = folder / "trials.csv"
    steps = folder / "steps.csv"
    with (
        cycles.open("w", newline="\n") as c,
        trials.open("w", newline="\n") as tr,
        steps.open("w", newline="\n") as st,
    ):
        cw, tw, sw = csv.writer(c), csv.writer(tr), csv.writer(st)
        cw.writerow(["start_utc", "end_utc", "grasp_attempts", "duration_s"])
        tw.writerow(["start_utc", "end_utc", "truth", "verdict", "bowl"])
        sw.writerow(["time_utc", "model", "device", "precision", "duration_ms"])
        t = LOOP_START
        devices = list(DETECT_MS)
        while t < LOOP_END:
            seconds = rng.uniform(*CYCLE_S)
            end = t + timedelta(seconds=seconds)
            cw.writerow(
                [
                    _iso(t),
                    _iso(end),
                    1 if rng.random() < FIRST_GRASP else 2,
                    seconds,
                ]
            )
            truth = GOOD if rng.random() < GOOD_SHARE else BAD
            right = rng.random() < SUCCESS
            bowl = truth if right else (BAD if truth == GOOD else GOOD)
            tw.writerow([_iso(t), _iso(end), truth, bowl, bowl])
            device = devices[int(rng.random() * len(devices))]
            ms = DETECT_MS[device] * (1 + rng.uniform(*DETECT_SPREAD))
            sw.writerow([_iso(t), "patchcore", device, "FP16", round(ms, 2)])
            t = end + timedelta(seconds=rng.uniform(*CYCLE_PAUSE_S))


def _anomaly(root: Path, rng: random.Random) -> None:
    folder = root / "lego-t1-dataset"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "results.csv").open("w", newline="\n") as handle:
        writer = csv.writer(handle)
        writer.writerow(["camera", "brick", "model", "image_AUROC", "image_F1"])
        for camera in CAMERAS:
            for model, base in ANOMALY_MODELS.items():
                for brick in BRICKS:
                    auroc = min(1.0, base + rng.uniform(*AUROC_SPREAD))
                    writer.writerow([camera, brick, model, round(auroc, 3), F1])


def write_fake_weekend(root: Path, seed: int | None = None) -> None:
    """Writes a synthetic Saturday and Sunday of station logs to ``root``."""
    rng = random.Random(seed)
    monitor = root / MONITOR
    monitor.mkdir(parents=True, exist_ok=True)
    _monitor(monitor, rng)
    _recordings(root)
    ids = _studio(root, rng)
    _inference(root, ids)
    _loop(monitor, rng)
    _anomaly(root, rng)
    _script_run(root, rng)
