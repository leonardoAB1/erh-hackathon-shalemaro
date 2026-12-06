"""Cloud training on Modal, for the Weekend view: what ran and how it helped.

    $PY -m shalemaro.bench.modal_runs collect   # station, Studio's python

Two kinds of run:

- Studio's own jobs with a Modal target, from its database (start, end,
  status) and the metrics of the model they made
- our scripts (``scripts/modal_train.sh``), downloaded to
  ``modal-models/<run>/``. Their wall time comes from the Modal app that ran
  them when ``monitor/modal_apps.json`` has it, else it is estimated from
  the steps

``collect`` saves ``modal app list --json`` to ``monitor/modal_apps.json``.
It is the only part that talks to Modal; reading stays offline and stdlib
only. Constants come from ``documentation/vla-training.md``.
"""

import argparse
import json
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from shalemaro.bench.paths import monitor_dir
from shalemaro.bench.summary import p50_p95
from shalemaro.bench.weekend import (
    CLOUD,
    HOUR_S,
    MODAL_APPS_FILE,
    MONITOR,
    PERCENT,
    Phase,
    PolicyRun,
    StepRow,
    Studio,
    _csv_rows,
    _epoch,
    _float,
    _policy_from_hparams,
    _r,
)

GPU = "H100"
USD_PER_GPU_HOUR = 4.0
"""Modal's H100: 146 episodes, 10 epochs is about 3 h and 12 USD."""
S_PER_STEP = 0.85
"""H100 seconds per training step, to estimate a run without app times."""
LAPTOP_S_PER_STEP = 4.0
"""The same step on the laptop's iGPU, which made cloud training a must."""
DEPLOYED_CHUNK_MS = 78.0
"""SmolVLA on the iGPU with OpenVINO, per 50-action chunk, measured."""
DEPLOYED_DEVICE = "GPU"
ACCELERATORS = ("GPU", "NPU")
ACTION_ERROR = "val/action_error"
BASELINE_POLICY = "act"
SCRIPT_RUNS = Path("modal-models")
STUDIO_MODELS = Path("studio") / "models"
APP_MATCH_S = 2 * HOUR_S
"""An app that stopped at most this long before a run was downloaded ran
it."""
APP_SLACK_S = 600.0
"""Clock slack between the app's stop and the download."""
CLI_TIMEOUT_S = 60
KEPT = "model kept"
CANCELLED = "cancelled"
FAILED = "failed"
STUDIO = "studio"
SCRIPT = "script"


@dataclass
class ModalRun:
    name: str
    source: str
    policy: str
    gpu: str
    start: float
    end: float
    measured: bool
    """Wall time from Studio or the Modal app; else estimated from steps."""
    outcome: str
    steps: int | None = None
    epochs: int | None = None
    best_action_error: float | None = None
    best_epoch: int | None = None
    curve: list[list[float]] = field(default_factory=list)
    wall_h: float = 0.0
    cost_usd: float = 0.0


@dataclass
class Modal:
    runs: list[ModalRun]
    phases: list[Phase]
    """Script runs only: Studio's cloud jobs are phases already."""
    summary: dict[str, Any]


def action_curve(
    metrics: Path,
) -> tuple[list[list[float]], int | None, int | None]:
    """``val/action_error`` per epoch, the last step and the epoch count."""
    per_epoch: dict[int, float] = {}
    steps = None
    epochs = None
    for row in _csv_rows(metrics):
        step = _float(row.get("step"))
        epoch = _float(row.get("epoch"))
        if step is not None:
            steps = max(steps or 0, int(step))
        if epoch is None:
            continue
        epochs = max(epochs or 0, int(epoch) + 1)
        error = _float(row.get(ACTION_ERROR))
        if error is not None:
            per_epoch[int(epoch)] = error
    curve = [[e, round(v, 3)] for e, v in sorted(per_epoch.items())]
    return curve, steps, epochs


def _first_metrics(folder: Path) -> Path | None:
    found = sorted(folder.glob("version_*/metrics.csv"))
    return found[0] if found else None


def read_apps(path: Path) -> list[tuple[float, float]]:
    """Start and stop of each stopped Modal app (a finished run)."""
    try:
        apps = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return []
    spans = []
    for app in apps if isinstance(apps, list) else []:
        if not isinstance(app, dict) or not app.get("stopped_at"):
            continue
        start = _epoch(str(app.get("created_at", "")))
        end = _epoch(str(app.get("stopped_at", "")))
        if start is not None and end is not None and end > start:
            spans.append((start, end))
    return spans


def _best(run: ModalRun) -> None:
    if run.curve:
        epoch, error = min(run.curve, key=lambda p: p[1])
        run.best_epoch, run.best_action_error = int(epoch), error


def studio_runs(root: Path, studio: Studio) -> list[ModalRun]:
    """Studio's jobs with a Modal target and the models they made."""
    job_model = {job: model for model, job in studio.model_jobs.items()}
    runs = []
    for job in studio.jobs:
        if job.kind != CLOUD:
            continue
        policy, _, status = job.detail.partition(", ")
        model_id = job_model.get(job.ref)
        metrics = (
            _first_metrics(root / STUDIO_MODELS / model_id)
            if model_id
            else None
        )
        curve, steps, epochs = (
            action_curve(metrics) if metrics else ([], None, None)
        )
        if model_id:
            outcome = KEPT
        else:
            outcome = CANCELLED if status.startswith("cancel") else FAILED
        run = ModalRun(
            job.label,
            STUDIO,
            policy,
            GPU,
            job.start,
            job.end,
            True,
            outcome,
            steps,
            epochs,
            curve=curve,
        )
        _best(run)
        runs.append(run)
    return runs


def script_runs(root: Path) -> list[ModalRun]:
    """Our own Modal runs, downloaded to ``modal-models/<run>/``."""
    base = root / SCRIPT_RUNS
    if not base.is_dir():
        return []
    apps = read_apps(root / MONITOR / MODAL_APPS_FILE)
    used: set[tuple[float, float]] = set()
    runs = []
    for folder in sorted(p for p in base.iterdir() if p.is_dir()):
        metrics = _first_metrics(folder)
        if metrics is None:
            continue
        curve, steps, epochs = action_curve(metrics)
        try:
            downloaded = metrics.stat().st_mtime
        except OSError:
            continue
        near = [
            (start, end)
            for start, end in apps
            if -APP_SLACK_S <= downloaded - end <= APP_MATCH_S
            and (start, end) not in used
        ]
        if near:
            start, end = min(near, key=lambda s: abs(downloaded - s[1]))
            used.add((start, end))
            measured = True
        else:
            end = downloaded
            start = end - (steps or 0) * S_PER_STEP
            measured = False
        kept = (folder / "model.ckpt").exists() or (folder / "exports").is_dir()
        run = ModalRun(
            folder.name,
            SCRIPT,
            _policy_from_hparams(metrics.with_name("hparams.yaml")),
            GPU,
            start,
            end,
            measured,
            KEPT if kept else CANCELLED,
            steps,
            epochs,
            curve=curve,
        )
        _best(run)
        runs.append(run)
    return runs


def _baseline(
    root: Path, studio: Studio, runs: list[ModalRun]
) -> dict[str, Any] | None:
    """The best ACT model, cloud or station: what SmolVLA had to beat."""
    candidates = [
        (r.name, r.best_action_error, r.curve)
        for r in runs
        if r.policy == BASELINE_POLICY and r.best_action_error is not None
    ]
    for model_id, policy in studio.policies.items():
        if policy != BASELINE_POLICY:
            continue
        metrics = _first_metrics(root / STUDIO_MODELS / model_id)
        curve = action_curve(metrics)[0] if metrics else []
        if curve:
            best = min(v for _, v in curve)
            candidates.append((studio.names.get(model_id, ""), best, curve))
    if not candidates:
        return None
    name, best, curve = min(candidates, key=lambda c: c[1])
    return {"name": name, "best_action_error": best, "curve": curve}


def _deployed(names: set[str], steps: list[StepRow]) -> tuple[float, str, bool]:
    """Latency of a cloud-trained model on the laptop, from ``steps.csv``
    when it was timed there, else the documented measurement."""
    lowered = {n.lower() for n in names}
    timed = [
        s.ms
        for s in steps
        if s.model.lower() in lowered and s.device in ACCELERATORS
    ]
    if timed:
        return p50_p95(timed)[0], DEPLOYED_DEVICE, True
    return DEPLOYED_CHUNK_MS, DEPLOYED_DEVICE, False


def read_modal(
    root: Path,
    studio: Studio,
    policy_runs: list[PolicyRun],
    steps: list[StepRow],
) -> Modal:
    runs = studio_runs(root, studio) + script_runs(root)
    runs.sort(key=lambda r: r.start)
    for run in runs:
        run.wall_h = round((run.end - run.start) / HOUR_S, 2)
        run.cost_usd = round(run.wall_h * USD_PER_GPU_HOUR, 2)
    phases = [
        Phase(
            CLOUD,
            run.name,
            run.start,
            run.end,
            f"{run.policy}, {run.gpu}, {run.outcome}"
            + ("" if run.measured else ", estimated"),
        )
        for run in runs
        if run.source == SCRIPT
    ]
    baseline = _baseline(root, studio, runs)
    better = [
        r
        for r in runs
        if r.policy != BASELINE_POLICY and r.best_action_error is not None
    ]
    best = min(better, key=lambda r: r.best_action_error or 0.0, default=None)
    improvement = None
    if baseline and best and baseline["best_action_error"]:
        base = baseline["best_action_error"]
        improvement = PERCENT * (base - (best.best_action_error or 0)) / base
    gpu_hours = sum(r.wall_h for r in runs)
    cost = sum(r.cost_usd for r in runs)
    names = {r.name for r in runs}
    on_laptop = [
        r for r in policy_runs if r.model in names and r.device in ACCELERATORS
    ]
    latency, device, timed = _deployed(names, steps)
    laptop_steps = sum(r.steps or 0 for r in runs)
    summary = {
        "gpu": GPU,
        "usd_per_gpu_hour": USD_PER_GPU_HOUR,
        "runs": [asdict(r) for r in runs],
        "baseline": baseline,
        "helped": {
            "gpu_hours": _r(gpu_hours, 1),
            "cost_usd": _r(cost, 0),
            "laptop_hours": _r(laptop_steps * LAPTOP_S_PER_STEP / HOUR_S, 0),
            "best_run": best.name if best else None,
            "best_action_error": best.best_action_error if best else None,
            "improvement_pct": _r(improvement, 0),
            "usd_per_pct": (_r(cost / improvement, 2) if improvement else None),
            "deployed_ms": _r(latency, 0),
            "deployed_device": device,
            "deployed_timed": timed,
            "laptop_runs": len(on_laptop),
            "laptop_run_hours": _r(
                sum(r.end - r.start for r in on_laptop) / HOUR_S, 1
            ),
        },
    }
    return Modal(runs, phases, summary)


def collect(python: str, out: Path) -> int:
    """Saves ``modal app list --json`` to ``out``; returns the app count."""
    result = subprocess.run(
        [python, "-m", "modal", "app", "list", "--json"],
        capture_output=True,
        text=True,
        timeout=CLI_TIMEOUT_S,
        check=True,
    )
    apps = json.loads(result.stdout)
    if not isinstance(apps, list):
        raise ValueError("modal app list did not return a list")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(apps, indent=1) + "\n", newline="\n")
    return len(apps)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    grab = sub.add_parser("collect", help="save modal app list --json")
    grab.add_argument(
        "--python",
        default=sys.executable,
        help="a python with the modal package and login (Studio's)",
    )
    grab.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    out = args.out or monitor_dir() / MODAL_APPS_FILE
    count = collect(args.python, out)
    print(f"Saved {count} Modal apps to {out}")


if __name__ == "__main__":
    main()
