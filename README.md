# erh-hackathon-shalemaro

Team shalemaro at the Intel Physical AI Challenge, European Robotics House,
Zurich, 4 to 6 December 2026.

An SO-101 arm picks Lego blocks, an Anomalib model on the inspection camera
tells perfect from defective ones, and the arm sorts each block into its
bowl. Everything runs on an Intel Core Ultra laptop through OpenVINO, split
across NPU, GPU and CPU.

<!-- diagram: loop -->
```mermaid
flowchart LR
    over[Overhead camera] --> survey[Survey]
    survey --> pick[Pick]
    grip[Gripper camera] --> pick
    pick --> insp[Inspect camera]
    insp --> det[Anomaly detect]
    det --> place[Place]
    place --> survey
    ik[IK takeover] -.-> pick
    ik -.-> place
```
<!-- /diagram -->

## Quick start

Station laptop: `bash scripts/setup_station.sh`. Your own laptop:
`bash scripts/setup_client.sh <station-host> <station-user>`. Details in
[documentation/setup.md](documentation/setup.md).

```
cd code
pixi install
pixi run test
```

## Where things are

```
code/shalemaro/     our Python library (perception, detect, policy, hmi, bench)
code/tests/         offline tests (pixi run test)
scripts/            things you run: setup, Studio patches, Modal training
documentation/      setup, architecture, VLA training
~/shalemaro-data/   all data on the station (not in git, backed up to HF)
```

## Common tasks

All on the station. `PY=~/physical-ai-studio/application/backend/.venv/bin/python`
(Studio's python) unless noted.

**Train a pick policy on Modal** (SmolVLA from our model, or ACT from scratch).
Dataset and model ids are the folder names in `~/shalemaro-data/studio/`.
Details: [documentation/vla-training.md](documentation/vla-training.md).

```bash
DATASET=<dataset id> BASE=~/shalemaro-data/studio/models/<id>/model.ckpt \
  RUN=smolvla-ft3 EPOCHS=10 bash scripts/modal_train.sh       # SmolVLA
DATASET=<dataset id> POLICY=act RUN=act-pick EPOCHS=10 bash scripts/modal_train.sh
bash scripts/modal_status.sh <RUN>                             # progress
DS_ID=<dataset id> BASE_ID=<parent model id> VER=<n> \
  bash scripts/modal_finish.sh <RUN>                           # into Studio
```

Then in Studio: Models → `<RUN>` → Run model → OpenVINO → GPU, task
`pick up the lego brick`, start from the rest pose. Best model so far:
`smolvla-ft` (val action error 6.45). Modal runs are in workspace
`leonardo-acha`; stop one with `$PY -m modal app stop -y <app id>`.

**Arm jitter with SmolVLA**: set the start noise (0 = none, 1 = original),
then reload the model in Studio:

```bash
$PY scripts/patch_studio_noise.py ~/shalemaro-data/studio/models/<id> --scale 0
```

**Calibrate the cameras** (Studio stopped; moves the arm). From `code/`.
Details: [perception/calib](code/shalemaro/perception/calib/README.md).

```bash
$PY -m shalemaro.perception.calib.calib check     # board visible?
$PY -m shalemaro.perception.calib.calib capture   # ~15 poses, SPACE saves
$PY -m shalemaro.perception.calib.calib solve     # -> calib.json
```

**Brick inspection (AnomalyDINO)**, with `~/anomalib-env`. From `code/`.
Details: [detect/anomalydino](code/shalemaro/detect/anomalydino/README.md).

```bash
A="env PYTHONPATH=. $HOME/anomalib-env/bin/python"
$A -m shalemaro.detect.anomalydino.make_dataset                # crops per brick
$A -m shalemaro.detect.anomalydino.benchmark --models anomalydino
```

Latency at 224×224: iGPU FP16 3 ms, NPU 37 ms, CPU 42 ms.

## Read next

- [documentation/studio-contributions.md](documentation/studio-contributions.md):
  our two fixes to Physical AI Studio (best epoch, Modal from a base model)
- [AGENTS.md](AGENTS.md): rules for everyone working here, human or agent
- [documentation/challenge.md](documentation/challenge.md): brief, judging,
  hardware, schedule, links to Physical AI Studio and Anomalib
- [documentation/architecture.md](documentation/architecture.md): loop,
  cameras, KPIs
- [documentation/so101-setup.md](documentation/so101-setup.md): arm setup
  and the motor ID fix
- [documentation/setup.md](documentation/setup.md): one-command setup of the
  station and your own laptop, links to every official guide
- [Data and backup](documentation/setup.md#data-and-backup): where recordings,
  depth and logs live on the station, and their Hugging Face backup
  [shalemaro-erh/shalemaro-data](https://huggingface.co/datasets/shalemaro-erh/shalemaro-data)
