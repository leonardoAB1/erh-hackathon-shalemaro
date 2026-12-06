# AnomalyDINO brick inspection

One AnomalyDINO model per brick, fitted on good crops only. DINOv2 patch
features of the good crops form a memory bank; a test patch far from every
stored patch is a defect. There is no training loop, so a new brick fits in
about 3 s on the CPU.

## Files

- `make_dataset.py`: Studio recording -> 224x224 brick crops per camera and
  brick. HSV seed -> largest blob -> convex hull -> GrabCut -> grey
  background. 15 varied views per brick plus 2 augmented copies (+-10 deg,
  +-10 % light, mirror). The last 25 % of each episode is held out
- `benchmark.py`: fits and tests AnomalyDINO (and PatchCore) per brick. Uses
  real defects in `test/defect/` if present, else draws fake ones (tape,
  marker, chip) into `test/defect_fake/`. Appends to `<root>/results.csv`
- `extract_frames.py`: sharp, varied frames from videos (helper for
  `make_dataset.py`, also usable alone)

Dataset layout (outside git, default `~/shalemaro-data/lego-t1-dataset`):

```
<camera>/<brick>/train/good  test/good  test/defect  test/defect_fake
```

## Run

Anomalib is not in pixi (too heavy for CI), so use `~/anomalib-env`
(Anomalib 2.8.0, CPU torch, OpenVINO), from `code/`:

```bash
cd code
PY="env PYTHONPATH=. $HOME/anomalib-env/bin/python"
$PY -m shalemaro.detect.anomalydino.make_dataset          # ~2 min
$PY -m shalemaro.detect.anomalydino.benchmark --models anomalydino
$PY -m shalemaro.detect.anomalydino.benchmark --camera gripper \
    --models anomalydino,patchcore
```

Paths are flags: `--db`, `--out`, `--root` (see `--help`).

## Results

Fake defects, 8 bricks, 5 good + 5 bad test crops each, 224x224.

| Camera | Model | AUROC | F1 | Fit/brick (CPU) |
|---|---|---|---|---|
| inspect | AnomalyDINO | 1.00 | 0.86 | 3 s |
| inspect | PatchCore | 0.99 | 0.82 | 37 s |
| gripper | AnomalyDINO | 0.94 | 0.79 | 3 s |
| gripper | PatchCore | 0.92 | 0.51 | 42 s |

Latency, OpenVINO, batch 1, 224x224, after warm-up, Core Ultra X9 388H:

| Model | CPU FP32 | iGPU FP32 | iGPU FP16 | NPU |
|---|---|---|---|---|
| AnomalyDINO | 42 ms | 15 ms | 3 ms | 37 ms |
| PatchCore | 48 ms | 13 ms | 3 ms | 36 ms |

First compile: CPU < 0.5 s, iGPU 0.5-2 s, NPU 2-3 s. Use iGPU FP16 for the
loop, NPU when the iGPU runs the policy, CPU as fallback.

## Known issues and fixes

- F1 is low because the threshold comes from ~5 images. Fix: per-brick
  threshold from held-out good crops plus real defects (record them in
  Studio as task "defect <brick>", put them in `test/defect/`)
- Only fake defects so far; FP16 accuracy not yet checked against FP32
- `AnomalyDINO(masking=True)` cannot export (sklearn PCA in numpy). We use
  `masking=False`: crops are already segmented and it scored higher
- PatchCore `engine.export(OPENVINO)` fails on ONNX; use
  `ov.convert_model(model, example_input=x, input=[1, 3, 224, 224])` with a
  wrapper returning `(pred_score, anomaly_map)`
- The NPU needs a static input shape `[1, 3, 224, 224]`
- iGPU needs `{"INFERENCE_PRECISION_HINT": "f16"}` for 3 ms (15 ms at FP32)
- `anomalib[xpu]` does not install; use CPU torch, OpenVINO does the
  offload. Anomalib >= 2.3 needed for AnomalyDINO

## Overlap with the rest of `detect/`

`export.py`, `anomalib_ov.py` and `bench.py` are the team's export,
inference and latency path (IR tree per camera/model/brick/precision, model
cards, `DefectResult`). Latency numbers above were measured with a
standalone script (not kept); use `bench.py` for new ones. `make_dataset.isolate` and
`identify.isolate_brick` both put the brick on the grey background. Run
`export.py` with `--model anomalydino` on the `benchmark.py` runs
(`<root>/runs`) to ship AnomalyDINO through the shared path.
