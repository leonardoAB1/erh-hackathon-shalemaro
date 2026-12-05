# Models

One folder per shipped model: the OpenVINO IR (`model.xml`, `model.bin`), a
`model.json` model card (data, metrics, device, latency) and the script that
trained or exported it. Weights and checkpoints during training stay out of
git.

## Anomalib detectors (one per camera and brick)

The PatchCore IR is about 128 MB per brick at FP32 (64 MB at FP16), too big
for git. These models live in the data folder, `~/shalemaro-data` on the
station, and are backed up with it:

```
~/shalemaro-data/models/anomalib/<camera>/<model>/<brick>/<PRECISION>/
    model.xml  model.bin  metadata.json  model.json
```

- `metadata.json`: written by the export. Input size, Anomalib's raw
  threshold and min/max, the source checkpoint
- `model.json`: the model card, written by the bench. Data, AUROC and F1
  from the dataset's `results.csv`, and one latency entry per device with
  its precision and input size. `device` names the fastest one

On the station, from `code/` of an up-to-date checkout:

```
PYTHONPATH=. ~/anomalib-env/bin/python -m shalemaro.detect.export \
    --runs ~/shalemaro-data/lego-t1-dataset/runs \
    --out ~/shalemaro-data/models/anomalib \
    --camera inspect --model patchcore --precisions FP32 FP16 INT8
PYTHONPATH=. ~/anomalib-env/bin/python -m shalemaro.detect.bench \
    --models ~/shalemaro-data/models/anomalib --camera inspect \
    --results ~/shalemaro-data/lego-t1-dataset/results.csv \
    --dataset ~/shalemaro-data/lego-t1-dataset
```

### Scoring on other teams' data

External data lives apart from ours, in `~/shalemaro-data/external/<source>/`
(see `documentation/architecture.md`, "Data from other teams"). Import
Quad Core's wrist camera frames, check the contact sheets in
`external/quadcore/review/`, copy the right cycles from
`labels.proposed.json` to `labels.json` (`"brick": null` for a brick that
is not in our kit, `"defect": true` for a defective one) and run again:

```
PYTHONPATH=. ~/anomalib-env/bin/python -m shalemaro.detect.external \
    quadcore-good --src <so101_brick_anomaly> --data ~/shalemaro-data
PYTHONPATH=. ~/anomalib-env/bin/python -m shalemaro.detect.external \
    quadcore-episodes --src <so101_pick_and_show> --data ~/shalemaro-data
```

The review sheets (16 captioned crops per cycle) are sized so a small
vision model can do the labelling: give it a reference sheet with a few of
our `train/good` crops per brick, ask for brick (or null) and defect per
cycle as JSON, then check every null-versus-brick call it is unsure of and
every defect by eye before writing `labels.json`. On the first Quad Core
run (2026-12-05) Haiku got colour and defects right but took their deep
blue 2x4 for our cyan `baby_blue_long` and their cream 2x4 for
`yellow_short`; a reviewed copy of the labels is kept with the data.
Result: `red_short` (two cycles with a black mark, 135 defect crops) and
`blue_short` match our kit; their other bricks do not.

Score our models on their real defects. `--source` is required for any
dataset other than ours, so its scores get their own keys in the card:

```
PYTHONPATH=. ~/anomalib-env/bin/python -m shalemaro.detect.bench \
    --models ~/shalemaro-data/models/anomalib --camera gripper \
    --dataset ~/shalemaro-data/external/quadcore \
    --defect-split test/defect_real --source quadcore
```

Train on several sources with `shalemaro.detect.train_mixed`: same
setup as the ours-only runs, a symlink tree per run under
`~/shalemaro-data/runs-mixed/` (each image named `<source>__<file>`), and
external cycles used for training are kept out of that source's test set.
It scores each test source on its own and appends the scores to
`runs-mixed/results.csv`:

```
PYTHONPATH=. ~/anomalib-env/bin/python -m shalemaro.detect.train_mixed \
    --data ~/shalemaro-data --camera gripper --brick red_short \
    --train ours quadcore:11,18 --test ours quadcore
```

A model trained on ours plus theirs is exported to
`~/shalemaro-data/models/anomalib-mixed/`, never over the ours-only IR.
