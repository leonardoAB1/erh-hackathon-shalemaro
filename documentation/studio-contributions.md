# Contributions to Physical AI Studio

Three small additions to Studio (`erh2026` branch), found while training and
running SmolVLA. They replace our Modal script
([vla-training.md](vla-training.md)) and the noise patch with settings in
Studio's GUI. 18 files, +179 / −45 lines (incl. 49 test lines, ~30 re-indented). Full diff:
[studio-contrib.patch](studio-contrib.patch).

## What you get in the GUI

| Where | New setting | Default |
|---|---|---|
| Train model dialog | checkbox **Keep best epoch by joint error** | off (= lowest val/loss, as before) |
| Models → model menu ⋮ → **Retrain** | can now **Run on** the Modal target (was local only) | – |
| Inference side bar (Play) | slider **Start noise (SmolVLA, Pi0.5)**, 0–1 | 1 (= as before) |

## 1. Keep the best epoch by joint error (option)

Studio saves the epoch with the lowest `val/loss`. For SmolVLA that number is
noisy: our first H100 run saved epoch 0 of 15. New option `keep_best_by`:
`val/loss` or `val/action_error` (joint error vs the demos, already logged by
every policy). With joint error our fine-tune kept epoch 6 of 8 (error 6.45).

## 2. Train on Modal from an existing model

Studio refused a base model on remote targets: it uploaded the dataset but
not the checkpoint. Now, for Modal, it uploads `model.ckpt` as `base.ckpt`
next to `dataset.zip` and the trainer resumes from it (weights only, like
local training). AWS Batch still refuses it.

## 3. Start noise slider

SmolVLA starts each action chunk from random noise; our models don't remove
all of it, so the arm shakes. The slider sets the noise scale for the next
Play (no model reload): 0 = smooth and repeatable, 1 = original. The model
process makes the noise itself, scaled, with the shape from the export's
`manifest.json`; the export's noise step keeps noise it is given. No change
to the `physicalai` runtime package.

## Files and lines (`application/…`)

| File | +/− | Feature |
|---|---|---|
| `backend/src/training/job.py` | +5 −1 | 1: `keep_best_by` field, `ModelCheckpoint(monitor=spec.keep_best_by)` |
| `backend/src/schemas/job.py` | +4 | 1: `keep_best_by` in the train payload |
| `backend/src/services/training_backends/local.py` | +1 | 1: payload → spec |
| `ui/src/features/models/train-model-dialog/training-parameters.tsx` | +19 | 1: checkbox + help |
| `ui/src/features/models/train-model-dialog/train-model-dialog.tsx` | +34 −34 | 1: state, sends `keep_best_by`; 2: Retrain lists Modal targets (mostly re-indent) |
| `backend/src/services/training_targets/remote.py` | +3 −2 | 2: allow base model for Modal |
| `backend/src/services/training_backends/modal.py` | +5 −1 | 2: upload `base.ckpt` |
| `backend/src/trainer/batch/storage.py` | +7 | 2: `base_checkpoint()` |
| `backend/src/trainer/batch/s3.py` | +3 | 2: `base_checkpoint()` → `None` |
| `backend/src/trainer/batch/__init__.py` | +1 −1 | 2: `RunOptions(resume_from=…)` |
| `backend/src/schemas/runtime_session.py` | +3 | 3: `noise_scale` in `ModelControlConfig` |
| `backend/src/runtime_session/controls/model.py` | +1 | 3: control → model |
| `backend/src/runtime_session/model.py` | +4 −1 | 3: sends `noise_scale` with each request |
| `backend/src/workers/model_worker.py` | +19 −1 | 3: makes the scaled noise; shape from manifest |
| `ui/src/features/runtime-session/workspace/inference-settings.tsx` | +9 | 3: remembered setting |
| `ui/src/features/runtime-session/workspace/inference-mode.tsx` | +14 −2 | 3: slider, sends `noise_scale` |
| `backend/tests/workers/test_model_worker_noise.py` | +44 | 3: tests (new) |
| `backend/tests/runtime_session/test_model.py` | +3 −2 | 3: run log now shows `noise_scale` |

## Checked

- ruff, prettier, tsc clean.
- Backend: 732 training/Modal tests, 15 model-runtime tests, 3 new noise
  tests pass. 27 runtime-session tests fail the same way on unmodified Studio
  on this laptop (environment, not these changes).
- UI: 81 tests (train dialog, inference) pass.
- Not yet tried on the robot or end to end on Modal.

## Put it in the live Studio (after judging)

The work is in a separate copy, `~/studio-contrib` (branch
`contrib/shalemaro`, not committed); the live `~/physical-ai-studio` is
untouched.

```bash
cd ~/physical-ai-studio
git apply --check ~/erh-hackathon-shalemaro/documentation/studio-contrib.patch   # dry run
git apply ~/erh-hackathon-shalemaro/documentation/studio-contrib.patch
# restart Studio backend and UI (tmux pai-backend / pai-ui), then for feature 2:
# Settings → Training Targets → Modal → Deploy (the trainer runs this code on Modal)
```

Undo: `git apply -R` with the same patch. Then PRs to
[open-edge-platform/physical-ai-studio](https://github.com/open-edge-platform/physical-ai-studio).
