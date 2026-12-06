# Anomaly detection with YOLO and Anomalib

Method by Marina, from her methodology note of 6 December 2026, with the
station integration and measurements added. Code:
`code/models/anomaly_detection/` (training, evaluation, the fusion script)
and `code/shalemaro/detect/fusion.py` (the cell's detector).

## 1. Overview

The station has three cameras: a fixed inspection camera that sees the
brick close up while the arm holds it, an overhead (top) camera, and a
wrist camera on the gripper. For each camera, a fine-tuned YOLO model finds
the brick, the box is cropped, and an Anomalib model trained only on good
bricks scores the crop.

The inspection camera makes the decision. Top and wrist can be fused with
it for robustness (section 7); that is implemented in Marina's script but
not wired into the cell and not measured yet.

## 2. Data

- **Bricks:** five LEGO bricks: three 2x4, one 2x2 and one 1x2, in green,
  dark green, blue, blue and pink
- **Detection data:** episodes recorded on the robot with all three
  cameras (LeRobot format). Bricks on a grid of five positions (four near
  the corners of the work area, one in the center), varied in color,
  orientation (including flipped) and position around each grid point.
  Episode counts: to be filled in
- **Anomaly data:** separate videos of normal and anomalous bricks (defect
  types: to be filled in). The inspection camera filmed the brick while the
  arm moved it, so the gripper is in view, as at run time
- **Frame extraction:** one frame about every 3 s per camera. Frames that
  barely differ from the last kept one, and frames too dark, too bright or
  heavily clipped, are dropped, then the blurriest 10% per camera.
  Near-duplicate removal reduces train/val overlap but does not rule it
  out; a split by episode would

## 3. Box labels and detector

A few frames were boxed by hand. A few-shot YOLOE detector (five visual
examples, image size 640) proposed boxes on the rest, corrected by hand in
makesense.ai. YOLOE found few bricks on the inspection and top cameras
(recall about 0.1) and most on the wrist (0.9), so inspection and top boxes
are mostly hand-drawn.

| Camera | Train photos | Val photos |
|---|---|---|
| Inspection | 60 | 22 (21 scored, 1 unlabeled) |
| Top | 64 | 28 |
| Wrist | 65 | 32 |

Each camera has its own fine-tune of yolo26n: 30 epochs, image size 640,
batch 8, patience 20, all layers trained, confidence 0.25, NMS IoU 0.45.
The sweep changed only color augmentation:

| Run | Augmentation |
|---|---|
| E0 | none |
| E1 | hue 0.05 |
| E1b | hue 0.5 |
| E2 | saturation 0.5 |
| E3 | value 0.4 |
| E4 | hue 0.5, saturation 0.5, value 0.4 |
| E5 | E4 plus left-right flip 0.5 |

**E1b on all three cameras.** It was the only setting with no missed and
no extra boxes on every camera, and stayed perfect on the inspection camera
across two repeated sweeps. The strong hue shift makes the detector ignore
color, which is what we want: a discolored brick must still be found and
cropped, and judging color is left to the anomaly model.

| Camera | Val images | Found | Extra | Missed | Mean IoU |
|---|---|---|---|---|---|
| Inspection | 21 | 21 | 0 | 0 | 0.923 |
| Top | 28 | 28 | 0 | 0 | 0.869 |
| Wrist | 32 | 32 | 0 | 0 | 0.965 |

Settings to avoid: E0 on top missed 4 of 28, E3 on wrist missed 10 of 32.
The val sets are small: zero errors in 21 to 32 images is consistent with a
true error rate up to about 10 to 14%. Top was validated only with one brick
on the table.

## 4. Crops for Anomalib

Anomalib never sees the full frame. Each box is cut to a square with a 5%
margin of the longer side, **pixels outside the box are set to black** so a
neighboring brick or the table cannot become the anomaly, and the crop is
kept at native size (`anomalib/crop.py`). Training crops were cut from hand
boxes; at run time the boxes come from YOLO, so the same crop must be used.

| Camera | Good crops | Defect crops (scoring only) | Typical side |
|---|---|---|---|
| Inspection | 81 | 25 | ~250 px (140 to 400) |
| Top | 92 | 25 | ~60 px (45 to 90) |
| Wrist | 96 | 24 | ~370 px (250 to 490) |

Anomalib resizes every crop to 256x256. For wrist that discards stud and
chip detail; for top the brick is only about 60 px, so the camera, not the
crop, is the limit.

**On the station this matters.** The first integration scored an unmasked
square crop (pad 0.10, replicated border). On station recordings that gave
good-vs-defect AUROC 0.70; with the masked crop it is 0.835 (#165,
section 6). `fusion.yaml` sets `crop: {mode: masked, pad: 0.05}`.

## 5. Anomaly models

Both models store features of good crops and score a new crop by its
distance to that memory; neither trains a network. Fitted in one pass,
seed 0.

- **PatchCore:** wide_resnet50_2, layers 2 and 3, pretrained, coreset ratio
  0.1, 9 neighbors, batch 16
- **AnomalyDINO:** vit_small_patch14_dinov2, 1 neighbor, masking off,
  coreset subsampling 0.1, batch 16 (eval 4). Its 14 px patches fit 224 or
  448 exactly, not 256

Half of the good crops were held out (seed 0); AUROC is held-out good
(40 to 48 per camera) against all defect crops (24 to 25 per camera).

| Camera | PatchCore AUROC | DINO AUROC | PatchCore F1 | DINO F1 | Selected |
|---|---|---|---|---|---|
| Inspection | 0.833 | 0.865 | 0.836 | 0.821 | AnomalyDINO |
| Top | 0.927 | 0.900 | 0.880 | 0.868 | PatchCore |
| Wrist | 0.809 | 0.934 | 0.792 | 0.939 | AnomalyDINO |

Models are compared on AUROC (threshold-free). F1 is at Anomalib's default
threshold, not the one used, and may be optimistic. Only the wrist gap is
larger than these test sizes resolve.

## 6. Decision in the cell

While the arm holds the brick at the inspect pose, the Inspector
(`shalemaro/detect/cell_parts.py`) takes **5 frames, 0.1 s apart** (the
fusion candidate's `frames` option; `[inspect] frame_interval_s`). Each
frame goes through the gates of Marina's script, in her order
(`shalemaro/detect/fusion.py`):

1. Exposure: mean grey level within 25 to 230, at most 20% clipped
2. YOLO finds a box (else `no_brick`)
3. The box does not touch the image edge (`cut_off`) and covers at least
   2% of the frame (`too_small`)
4. Less than 0.5% of pixels changed since the previous frame (`moving`)
5. Masked crop, then the blur gate if `min_sharpness` is set (`blurry`)

The remaining crops are scored. The raw score becomes a z-score with the
mean and spread of good-brick scores (`calib.json`), and **the brick gets
the highest z of its judged frames**, compared with the threshold. If no
frame could be judged, the result scores exactly the threshold, so the cell
treats it as unsure: it looks again, then asks the operator. It never
passes an unseen brick.

### Calibration on station recordings

Inspection stream (YOLO, then AnomalyDINO), CPU, FP32, 640x480 frames, masked
crop resized to 256x256. Data: Studio recordings on the station,
`lego-t1-dataset` (good bricks shown to the inspect camera, 9 episodes),
`anomalous` (defective bricks, 11 episodes) and `pick-grasp-combined` (good
bricks during whole picks, 146 episodes), scored on 6 December 2026.

| Decision unit | Crop | AUROC good vs defect | AUROC picks vs defect |
|---|---|---|---|
| Single frame | square (before #165) | 0.697 | 0.466 |
| Single frame | masked | 0.835 | 0.489 |
| Max over 5 gated frames (judged) | masked | **0.857** | 0.539 |
| Episode median | masked | 0.96 | |

Threshold: **z 2.01**, the 98th percentile of good inspections (5-frame
windows), in `fusion.yaml`. At that threshold, over the judged windows:

| Set | Windows | Judged | Flagged bad |
|---|---|---|---|
| Good (lego-t1-dataset) | 156 | 75% | 3% |
| Defect (anomalous) | 102 | 80% | 37% |
| Good during picks | 646 | 30% | 18% |

Windows not judged go to the operator as unsure. The pick frames come from
the whole pick, not the inspect pose, so they are a worst case; most of
them have no brick in view or a cut-off box.

### Latency

On the station (Core Ultra X9 388H), CPU, PyTorch FP32, run from the HMI's
Python through the worker in `~/anomalib-env`
(`shalemaro/detect/fusion_worker.py`):

| Step | Latency |
|---|---|
| First inspection (loads YOLO and AnomalyDINO) | 4 to 5 s |
| One frame, brick found and scored | 60 to 70 ms |
| One frame, skipped by a gate | 15 to 25 ms |
| One inspection, 5 frames 0.1 s apart | 0.56 to 0.74 s |

### Running it

- Weights: `shalemaro-erh/shalemaro-data` on Hugging Face, `models/marina/`
  (`yolo/<camera>.pt`, `anomalib/<camera>_<model>.ckpt`); on the station in
  `~/shalemaro-data/models/marina/`, synced by the backup loop
- Config: `code/models/anomaly_detection/fusion_inspector/configs/fusion.yaml`
  for both Marina's CLI and the cell; `calib.json` next to the weights
- In the cell: the `fusion` candidate of `[models.anomaly]` in
  `code/station.toml`, the default, on OpenVINO in the HMI's Python (see
  OpenVINO below). `fusion-torch` runs her PyTorch checkpoints instead, on
  CPU in a worker under `~/anomalib-env`, because the HMI's Python
  (Studio's) has neither Anomalib nor ultralytics. Both, and the per-brick
  PatchCore and AnomalyDINO, are selectable from the HMI
- Recalibrate after a lighting change: score good (and defect) inspections
  through the same pipeline and set `mean`, `std` and the threshold.
  Marina saw a model calibrated on offline crops flag every live brick

### OpenVINO

The inspection models, exported on the station from her checkpoints into
`~/shalemaro-data/models/marina/openvino/{yolo,anomalydino}/inspection/
<FP16|FP32>/` (synced to Hugging Face):

- YOLO: ultralytics `format="openvino"`, input 1x3x640x640, output 1x5x8400
  (box centre, size, brick score). `shalemaro/detect/fusion_ov.py`
  letterboxes the frame as ultralytics does and runs NMS itself
- AnomalyDINO: Anomalib's OpenVINO export with the post-processor removed,
  so `pred_score` is the raw score `calib.json` is in (the default export
  normalizes and clips it). Input 1x3x256x256; shrinking crops are resized
  by area, like Anomalib's antialiased resize
- `fusion.yaml`: the inspection stream's `backend: openvino`, `yolo_ir`,
  `anomaly_ir`, `precision`. The gates, crop and calibration are unchanged

Against PyTorch on the same frames: YOLO box IoU mean 0.967 (min 0.89), raw
score difference mean 0.0064, max 0.038 (z 0.15 per 0.01).

Per frame (YOLO, then AnomalyDINO), Studio's Python, OpenVINO 2026.5, Core
Ultra X9 388H, 640x480 frames, mean after warmup, 6 December 2026:

| Device | Precision | Per frame | First compile |
|---|---|---|---|
| GPU | FP16 | 10.4 ms (YOLO 7.1, DINO 3.3) | 1 to 2.5 s |
| GPU | FP32 | 9.9 ms | 1 to 2.5 s |
| NPU | FP16 | 23.9 ms | 6.5 s |
| NPU | FP32 | 24 ms | 6.5 s |
| CPU | FP16 | 99.8 ms | |
| CPU | FP32 | 120 ms | |
| CPU (PyTorch worker) | FP32 | 60 to 70 ms | 4 to 5 s |

The default is GPU FP16. Over the 5-frame windows on GPU FP16: AUROC 0.868
good against defect (0.857 on PyTorch); judged windows good 76 %, defect
82 %; flagged at z 2.01: good 2 %, defect 31 %, good during picks 16 %. The
threshold stays at 2.01.

## 7. Optional fusion of three cameras

Top and wrist can be added: each camera's raw score is turned into a
z-score with its own good-brick calibration, the brick score is the highest
z over cameras, and the threshold is set on that fused score with
validation bricks. A camera can also run detection only. Fusion adds views
from above and from the gripper, so a defect hidden from the inspection
camera can still be seen, and less dependence on one bad frame. It costs
compute, and with the max rule a false alarm from any camera flags the
brick, so every camera must be calibrated. `fusion_inspector.py run` does
this standalone; the cell uses the inspection stream only.

## 8. Limitations

- Small data: 21 to 32 val images per detector, 24 to 25 defect crops per
  anomaly model
- Marina's results come from recordings under one lighting session; the
  station calibration also uses recordings, not live frames
- Good bricks during picks overlap with defects on single frames; live runs
  at the inspect pose with known bricks are the real test
- Running inspection alongside the VLA policy is untested for camera access
  and compute
- Three-camera fusion is tested only on synthetic video
- The top camera sees the brick at about 60 px
- Some train/val overlap between frames of one episode is possible
