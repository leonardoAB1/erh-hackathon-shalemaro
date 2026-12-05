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
