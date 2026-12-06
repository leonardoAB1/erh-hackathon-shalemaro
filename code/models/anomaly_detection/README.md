# Anomaly detection (Marina)

Method, data, results and how the cell uses it:
[documentation/anomaly-detection.md](../../../documentation/anomaly-detection.md).

YOLO brick detection for all three cameras (top, inspection, wrist), Anomalib
PatchCore and AnomalyDINO trained per camera on the crops, and a fusion
inspector that turns the three streams into one decision per brick.

These are training and evaluation scripts. They run in the station's
Anomalib environment (`~/anomalib-env`: ultralytics, anomalib, torch,
pyyaml), not in the pixi environment, and ruff skips this folder. The paths
in the docstrings are from the layout they were written in (`hackathon/...`);
pass your own with the flags.

| Folder | What it does |
| --- | --- |
| `object_detection/` | Bench builder, labelling, YOLO / YOLOE methods `m1`-`m5`, train with a sweep on val, evaluate (IoU 0.5), figures |
| `anomalib/` | `crop.py` square crops around the detected box, `train.py` Anomalib on good crops (val for the threshold), `test.py` on raw photos, `show.py` |
| `fusion_inspector/` | `cameras/fusion_inspector.py`: one YOLO and one anomaly model per stream, gates (exposure, motion, sharpness, box), per-stream z-score, late fusion (`max` or `mean`) |

## Fusion inspector

```
python fusion_inspector/cameras/fusion_inspector.py calibrate \
    --config fusion_inspector/configs/fusion.yaml --stream inspection \
    --good <val/good> [--defect <val/defect>]
python fusion_inspector/cameras/fusion_inspector.py run \
    --config fusion_inspector/configs/fusion.yaml
```

**Crops:** the released checkpoints were trained on `anomalib/crop.py`
crops: a square around the YOLO box with pad 0.05 and everything outside
the box black. `fusion.yaml` uses the same (`crop: {mode: masked, pad:
0.05}`). The older `square` mode (replicated border, no mask) scored
good-vs-defect AUROC 0.70 on station recordings, against 0.835 masked.

**Config:** `fusion_inspector/configs/fusion.yaml` is the one config, used by
the CLI and by the station (`[models.anomaly]` fusion candidate). Paths may
use `~`; relative ones are relative to the yaml. The calibration
(`calib.json`) is machine data in `~/shalemaro-data/models/marina/`.

The workflow in its docstring matters: train and calibrate on crops made by
this pipeline, not crops made another way. The models were trained under the
lighting of Saturday evening and from recordings, so recalibrate on good
crops under the current light before trusting the threshold.

## Weights

YOLO `.pt` and Anomalib `.ckpt` files are not committed (the root
`.gitignore` ignores them); their training configs, val metrics and sweep
CSVs in `weights/` and `results/` are. On the station the weights go in
`~/shalemaro-data/models/marina/`, which the backup loop uploads to the
Hugging Face dataset `shalemaro-erh/shalemaro-data` within 10 minutes. The
Anomalib checkpoints are already there under `models/marina/anomalib/`.

For the demo the models are exported to OpenVINO IR with a model card
(`code/models/README.md`), so they can run on the NPU and iGPU.
