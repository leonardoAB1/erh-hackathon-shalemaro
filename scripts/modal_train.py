"""Train a Studio SmolVLA or ACT on a Modal GPU, starting from our checkpoint.

Studio's own Modal target cannot start from a base model, so this runs
Studio's trainer (same image, plus our local Studio code) and uploads the
dataset and checkpoint to the Modal Volume `shalemaro-ft` itself. The best
epoch is chosen by val/action_error, not val/loss.
See documentation/vla-training.md; start runs with scripts/modal_train.sh.

    PY=~/physical-ai-studio/application/backend/.venv/bin/python
    FT_DATASET=<dataset folder> FT_BASE=<model.ckpt> \\
        $PY -m modal run --detach scripts/modal_train.py --run smolvla-ft
"""

import io
import json
import os
import shutil
import sys
import time
from pathlib import Path

import modal

HOME = Path.home()
STUDIO = HOME / "physical-ai-studio"
DATASETS = HOME / "shalemaro-data/studio/datasets"
MODELS = HOME / "shalemaro-data/studio/models"
DATASET = Path(
    os.environ.get(
        "FT_DATASET", DATASETS / "a2d6cc58-02c9-406b-b981-ed2e06cb9dc1"
    )
)
BASE = Path(
    os.environ.get(
        "FT_BASE", MODELS / "906b5f98-981c-4f7b-b561-fa62b4341f9b/model.ckpt"
    )
)
GPU = os.environ.get("FT_GPU", "H100")
CAMERAS = {"overhead cam": 0, "gripper": 1, "inspect camera": 2}

app = modal.App("shalemaro-finetune")
vol = modal.Volume.from_name("shalemaro-ft", create_if_missing=True)


def skip(p):
    junk = {".venv", "__pycache__", "node_modules", ".git"}
    return bool(junk & set(Path(p).parts)) or str(p).endswith(".orig")


image = (
    modal.Image.from_registry(
        "ghcr.io/open-edge-platform/physicalai-trainer-cuda:main",
        setup_dockerfile_commands=["RUN python -m ensurepip --default-pip"],
    )
    .env({"PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"})
    # our Studio code (erh2026) goes first on sys.path: trainer matches laptop
    .add_local_dir(STUDIO / "library/src", "/studio/library/src", ignore=skip)
    .add_local_dir(
        STUDIO / "application/backend/src", "/studio/backend/src", ignore=skip
    )
)


def keep_best_action_error():
    """Make Studio keep the checkpoint with the lowest val/action_error.

    Studio keeps the lowest val/loss. For SmolVLA that is noisy and was
    lowest after epoch 0, so our first run shipped a 613-step model.
    """
    import lightning.pytorch.callbacks as cb

    class BestByActionError(cb.ModelCheckpoint):
        def __init__(self, *a, **kw):
            kw.update(monitor="val/action_error", mode="min")
            super().__init__(*a, **kw)

    cb.ModelCheckpoint = BestByActionError  # job imports it at call time


@app.function(
    image=image,
    gpu=GPU,
    cpu=16,
    memory=65536,
    timeout=8 * 3600,
    volumes={"/vol": vol},
)
def train(run: str, epochs: int, batch: int, resume: bool, policy: str):
    sys.path[:0] = ["/studio/library/src", "/studio/backend/src"]
    from training.job import RunOptions, TrainingJobSpec, run_training_job

    vol.reload()
    data = Path("/tmp/dataset")
    if not data.exists():  # local disk decodes video much faster than Volume
        shutil.copytree("/vol/dataset", data)
    spec = TrainingJobSpec(
        policy=policy,
        max_epochs=epochs,
        batch_size=batch,
        val_split=0.1,
        precision="bf16-mixed",
        augment_images=True,
        device_type="cuda",
        device_index=0,
        image_key_reorder_map=CAMERAS,
        export_backends=["torch", "openvino"],
        run_options=RunOptions(
            resume_from="/vol/base/model.ckpt" if resume else None
        ),
    )
    print(spec.model_dump_json(indent=1), flush=True)
    keep_best_action_error()

    t0 = time.time()

    def report(progress, message, extra=None):
        info = " ".join(f"{k}={v}" for k, v in (extra or {}).items())
        line = f"{progress}% {message or ''} {info}"
        if line != getattr(report, "last", None):
            report.last = line
            print(f"[{time.time() - t0:6.0f}s] {line}", flush=True)

    out = Path("/tmp/out") / run
    run_training_job(
        spec,
        dataset_root=data,
        output_dir=out,
        cache_dir=Path("/tmp/cache") / run,
        report=report,
        should_stop=lambda: False,
    )
    dest = Path("/vol/outputs") / run
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(out, dest)
    vol.commit()
    print(f"done in {(time.time() - t0) / 60:.0f} min -> outputs/{run}")
    return f"outputs/{run}"


@app.local_entrypoint()
def main(
    run: str = "smolvla-ft",
    epochs: int = 8,
    batch: int = 64,
    scratch: bool = False,
    reupload: bool = False,
    policy: str = "smolvla",
):
    scratch = scratch or policy != "smolvla"  # only SmolVLA uses our ckpt
    info = json.loads((DATASET / "meta/info.json").read_text())
    eps, frames = info["total_episodes"], info["total_frames"]
    print(f"dataset {DATASET.name}: {eps} episodes, {frames} frames")
    stamp = f"{eps}-{frames}-{BASE}"  # new dataset or new base -> re-upload
    try:
        have = b"".join(vol.read_file("dataset/.stamp")).decode()
    except Exception:
        have = ""
    if reupload or have != stamp:  # upload only when the dataset changed
        if have:
            vol.remove_file("dataset", recursive=True)
        with vol.batch_upload(force=True) as up:
            up.put_directory(str(DATASET), "dataset")
            up.put_file(str(BASE), "base/model.ckpt")
        with vol.batch_upload(force=True) as up:
            up.put_file(io.BytesIO(stamp.encode()), "dataset/.stamp")
        print("uploaded dataset + base checkpoint")
    start = "scratch" if scratch else BASE.parent.name
    print(f"training {policy} {run} on {GPU}: {epochs} ep, batch {batch}")
    print(f"starting from {start}")
    # spawn, not remote: the run keeps going even if this process or the
    # network dies (a dropped connection cancelled a .remote() run at epoch 7)
    call = train.spawn(run, epochs, batch, not scratch, policy)
    print(f"running on Modal as {call.object_id}; safe to close this")
