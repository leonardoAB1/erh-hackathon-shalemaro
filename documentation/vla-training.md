# VLA training (SmolVLA and ACT)

Record pick demos in Physical AI Studio → train on a Modal cloud GPU → run on
the laptop's iGPU with OpenVINO, from Studio.

Why our own scripts instead of Studio's training dialog:

1. Studio **can't start from a model we already trained** on Modal.
2. Studio **keeps the epoch with the lowest `val/loss`**. For SmolVLA that is
   noisy: our first run kept epoch 0 and threw away 14 epochs. Ours keeps the
   lowest **`val/action_error`** (joint error vs the demos).

All commands run on the station from the repo root, with Studio's python
(`PY=~/physical-ai-studio/application/backend/.venv/bin/python`), not pixi.

## 1. Record data

In Studio, task text exactly `pick up the lego brick`, always start from the
rest pose. What worked for us: one brick at a time, same orientation, 5 spots
× 5 episodes, plus 10–15 at random spots. ~100–150 episodes in total.

Merge two datasets into a new one (one task text for all):

```bash
$PY scripts/merge_datasets.py <dataset id A> <dataset id B> <new name>
```

Dataset ids = folder names in `~/shalemaro-data/studio/datasets/`.

## 2. Train on Modal

```bash
# SmolVLA, continuing from one of our models
DATASET=<dataset id> BASE=~/shalemaro-data/studio/models/<model id>/model.ckpt \
  RUN=smolvla-ft3 EPOCHS=10 bash scripts/modal_train.sh
# ACT, always from scratch
DATASET=<dataset id> POLICY=act RUN=act-pick EPOCHS=10 bash scripts/modal_train.sh
```

- Runs in the background on an H100 (`FT_GPU=A100` to change). Closing SSH,
  the laptop or Claude does not stop it.
- Epochs: SmolVLA from our model 5–10, ACT 10. Batch: 64 SmolVLA, 32 ACT.
  The best epoch is kept, so extra epochs cost money but not quality.
- Time: ~0.85 s per step; steps per epoch ≈ frames × 0.9 / batch.
  146 episodes, 10 epochs ≈ 3 h ≈ 12 USD.
- Training sees **all** episodes in the dataset, old and new. The dataset is
  uploaded again only when it changed.
- One run per run name at a time (same name = they overwrite each other).

ACT in Studio's own dialog instead: policy ACT, batch 32, 10 epochs, Modal
target. It works, but keeps the lowest `val/loss`, not the best epoch.

## 3. Watch, stop

```bash
tail ~/shalemaro-data/logs/modal/<RUN>.log
bash scripts/modal_status.sh <RUN>              # scores so far (finds the container, retries)
$PY -m modal container list                 # ta-... id
$PY -m modal container exec --no-pty <ta-id> -- sh -c \
  "grep -v ',,,,,,,,' /tmp/cache/<RUN>/version_0/metrics.csv | cut -d, -f1,3,5"
# epoch, step, val/action_error (lower is better)
$PY -m modal app list
$PY -m modal app stop -y <app id>           # needs -y
```

For the HMI's Weekend view, save the app list (start and stop of each run)
to the monitor folder; the view reads it offline:

```bash
cd code && $PY -m shalemaro.bench.modal_runs collect   # monitor/modal_apps.json
```

Web: modal.com, workspace **`leonardo-acha`** (the station's login, not your
personal one), app `shalemaro-finetune`.

## 4. Import and run on the robot

```bash
DS_ID=<dataset id> BASE_ID=<parent model id> VER=<n> bash scripts/modal_finish.sh <RUN>
```

Downloads the run, applies the noise fix, imports it into Studio. Run it once
(twice = two copies). Then in Studio: **Models → `<RUN>` → Run model →
OpenVINO → GPU**, asynchronous, 30 Hz, next chunk at 0.5 (0.3 if twitchy),
task `pick up the lego brick`, start from the rest pose. iGPU ≈ 78 ms per
50-action chunk.

## Noise fix (SmolVLA only)

SmolVLA starts each action chunk from random noise and removes it step by
step; ours leaves some in, so the arm shakes. `patch_studio_noise.py` adds a
`scale` to Studio's noise step and sets it per model (0 = no noise, 1 =
original). `modal_finish.sh` sets 0. To try another value:

```bash
$PY scripts/patch_studio_noise.py ~/shalemaro-data/studio/models/<id> --scale 0.3
```

Then stop, unload and load the model in Studio. `setup_station.sh` re-applies
the patch after a Studio update.

## Models and datasets (6 Dec 2026, H100, bf16)

| Model | Id | From | Data | Epochs | Best val/action_error |
|---|---|---|---|---|---|
| SmolVLA-h100gpu | `906b5f98…` | SmolVLA base | 38 clutter eps | 15, kept 0 | missed by ~10°/joint |
| smolvla-ft | `6c05fd83…` | SmolVLA-h100gpu | pick-demos, 97 eps | 8 | **6.45** (epoch 6) |
| ACT (Studio) | – | scratch | pick-demos, 97 eps | 15 | ~9.6, flat |
| smolvla-ft2 | `24d19d04…` | smolvla-ft | pick-grasp-combined, 146 eps | 5 recorded (run of 10 stopped) | **4.21** (epoch 4) |

Datasets: pick-demos `a2d6cc58…`, grasping-skill `822061a3…`,
pick-grasp-combined `4ec7672e…` (= both, use this). Units: Studio joint scale
(−100 to 100, gripper 0 to 100).

## Known issues

- SmolVLA doesn't compile on the NPU (int64 and bf16 ops): use the iGPU.
  ACT or the Anomalib model are the NPU candidates.
- Training on the laptop's iGPU is far too slow (~4 s per step).
- Modal credits go fast (H100 ≈ 4 USD/h). Stop runs you don't need.
