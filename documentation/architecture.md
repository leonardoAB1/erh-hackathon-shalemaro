# Architecture

## Loop

<!-- diagram: loop -->
```mermaid
flowchart LR
    top[Top camera] --> det[Anomalib detect]
    side[Side camera] --> det
    wrist[Wrist camera] --> pol
    det --> sel[Policy select]
    sel --> pol[ACT policy]
    pol --> arm[SO-101 arm]
    arm --> top
```
<!-- /diagram -->

## Cycle state machine

`shalemaro/orchestrator.py` runs one block per cycle. The run layer
(ISA-88) is what the operator commands: Ready, Running, Paused, Stopped,
Emergency stop, Fault. Auto mode loops until the pick area is empty; Step
mode runs one cycle.

<!-- diagram: cycle -->
```mermaid
stateDiagram-v2
    [*] --> Survey
    Survey --> Pick: block found
    Survey --> [*]: area empty
    Pick --> CheckGrasp
    CheckGrasp --> Survey: missed
    CheckGrasp --> Identify: holding
    Identify --> Inspect
    Inspect --> Decide
    Decide --> Inspect: unsure
    Decide --> Ask: still unsure
    Decide --> Place: verdict
    Ask --> Place
    Place --> Home
    Home --> Log
    Log --> [*]
```
<!-- /diagram -->

Pick, Place and Home run through the supervisor (`supervisor.py`): the
learned skill (ACT, later a VLA) first, then the classical fallback (pose
estimation and IK, or a taught pose) when a monitor fails it: timeout,
stall, no grasp, block lost, out of reach, diverging, pose error. After
three learned failures of a step in a run, the step goes to its fallback
first. Every fallback is an event with its reason and is counted in
`cycles.csv`.

Stations, their tags and the rules live in `code/station.toml`. A tray's
role follows its AprilTag, not its colour. The HMI reads `Snapshot`
(`contracts.py`).

## Cameras

| Camera | Device | Role |
|--------|--------|------|
| Top | RealSense D415 | Workspace overview, block positions, policy input |
| Side | 4K webcam | Inspection: crops for Anomalib |
| Wrist | SO-101 wrist camera | Policy input for grasping |

## Policies

Three ACT policies, each trained from leader-arm demonstrations:

- `pick`: pick a block and present it to the side camera
- `sort_good`: place an accepted block in the good bowl
- `sort_bad`: place a defective block in the bad bowl

The orchestrator runs `pick`, reads the defect signal and runs the matching
sort policy. A small VLA in place of the policy selector is compared against
the ACT set once the loop works.

## Defect detection

Anomalib trained on good blocks only, with augmentation, on crops of about
150 px from the side camera. Output per block: label, score and mask.

### Data from other teams

Two teams at the challenge published open (apache-2.0) data of a Duplo kit
like ours. Team Quad Core's is the useful one for the detector:

| Dataset | Content | Use |
|---|---|---|
| `1clarkj/so101_brick_anomaly` | good-only frames, wrist and side camera | more `train/good` (wrist only) |
| `1clarkj/so101_pick_and_show` | 221 episodes; cycles in episodes 0-96 include defective bricks | real defects, `test/defect_real` |
| `sjain254/final_erh_dataset` | 330 inspect and place episodes | policy data, not used yet |

`shalemaro.detect.external` turns their wrist camera frames into our
224 px crops. Their side camera does not crop cleanly (plates and
cardboard), and their kit differs from ours (their lime brick is 2x2), so
a person names the brick of each cycle in `labels.json` after looking at
the review contact sheets.

The sources never mix on disk: ours is `lego-t1-dataset`, theirs is
`external/quadcore/` with a `SOURCE.json` and a `manifest.csv`. Our models
train on our data only. A model that also uses theirs goes in
`models/anomalib-mixed/`, and the bench reports scores per source
(`quadcore_test_F1` next to our `test_F1`), never pooled.

First run, 2026-12-05, on the station. Gripper camera, PatchCore, FP16
IR, 256x256 input, exported from `lego-t1-dataset/runs/gripper/Patchcore`.
F1 and accuracy are the same on CPU, GPU and NPU:

| Brick | Test set | Images (bad) | F1 | Accuracy | p50 CPU / GPU / NPU |
|---|---|---|---|---|---|
| red_short | ours, defect_fake | 10 (5) | 0.667 (NPU 0.769) | - | 124 / 7.8 / 84 ms |
| red_short | quadcore, defect_real | 362 (135) | 0.543 | 0.373 | 91 / 6.9 / 132 ms |
| blue_short | ours, defect_fake | 10 (5) | 0.571 (GPU, NPU 0.333) | - | 92 / 5.8 / 70 ms |
| blue_short | quadcore, good only | 239 (0) | - | 1.000 | 94 / 7.1 / 71 ms |

- Our blue_short model calls all 239 of Quad Core's good crops good, so
  it carries over to their camera
- Our red_short model scores every Quad Core crop at 1.0, good or bad
  (AUROC 0.5): their red brick and light are out of its range, so no
  threshold fixes it. It is also borderline on our own good test crops
  (median score 0.544 against a threshold of 0.5)
- The normalisation is baked into the IR, so only clipped 0..1 scores
  come out. Threshold tuning on external data needs the raw score

Retrained red_short (gripper, PatchCore, default Anomalib setup, fit on
the station CPU) with `shalemaro.detect.train_mixed`. Quad Core test is
good cycles 25 and 31 plus defect cycles 4 and 15, never trained on.
Anomalib moves half of each test set into validation (threshold and
normalisation), so about half is scored. AUROC is threshold free; F1 uses
the threshold from our own validation half:

| Trained on (images) | Test | Scored | AUROC | F1 | Median good / bad | Fit |
|---|---|---|---|---|---|---|
| ours (45) | ours, fake | 6 | 0.778 | 0.800 | 0.00 / 0.77 | 137 s |
| ours (45) | quadcore, real | 182 | 0.437 | 0.531 | 0.60 / 0.59 | 137 s |
| ours + quadcore 11, 18 (188) | ours, fake | 6 | 0.778 | 0.800 | 0.08 / 0.62 | 758 s |
| ours + quadcore 11, 18 (188) | quadcore, real | 110 | 0.862 | 0.696 | 0.06 / 0.52 | 758 s |
| quadcore 11, 18 (143) | ours, fake | 6 | 0.778 | 0.800 | 0.32 / 0.73 | 375 s |
| quadcore 11, 18 (143) | quadcore, real | 110 | 0.903 | 0.642 | 0.00 / 0.50 | 375 s |

- PatchCore does catch real marks once it has good images from the same
  camera and light: AUROC 0.44 -> 0.86 (mixed) or 0.90 (theirs only)
- Adding their images did not lower the score on our fake defects; our
  test set (10 crops, 6 scored) is too small to show more
- For the demo: record more good crops under the demo light, rather than
  tuning the threshold
- Fit times were taken with the station busy (load about 18)

PatchCore training on the station's Intel GPU, 2026-12-05: the two steps
of a fit (wide_resnet50 layer 2 and 3 features at 256x256, batch 8, then
a greedy coreset of 10% with a 128-d projection) at the size of the mixed
red_short run, 188 images and 192,512 patches, FP32, station idle. Run
in Studio's venv (torch 2.15.0+xpu); `~/anomalib-env` has the CPU build:

| Device | Features | Coreset | Total |
|---|---|---|---|
| GPU, Arc B390 (XPU) | 2.0 s | 48.1 s | 50 s |
| CPU | 15.0 s | 237.6 s | 253 s |

## Defect type

Anomalib answers good or bad and returns where the defect is (anomaly map and
mask). A second step names the kind of defect in that region:

1. **Rules on the mask**: position, size, shape and colour. A defect on the
   stud grid reads as a missing or broken stud, a colour shift over the whole
   brick as wrong colour, a small elongated region at an edge as a crack or
   chip. No training, near-zero latency, easy to explain; covers only the
   types we define
2. **Few-shot similarity on the defect crop**: features from a pretrained
   model (DINOv2 or CLIP, exported to OpenVINO, on the NPU) compared with 5
   to 10 labelled examples per type. A crop far from every known type is
   `unknown`, so new defects are still rejected and flagged
3. **Zero-shot text prompts** ("a cracked brick", "a brick with a missing
   stud") with a CLIP-style model, for example Anomalib's WinCLIP. No labels;
   a baseline to compare against

Order: rules first, then few-shot for the types the rules confuse, with
`unknown` as the fallback. Zero-shot only as a comparison.

The type is used in three places:

- **Sorting**: when the kickoff rules route by type (for example repairable
  against scrap), the type chooses the bowl, or becomes the language
  instruction for a VLA policy
- **Defect Pareto**: count per type over a run, so production sees which
  defect to fix first
- **Device placement**: the type model runs next to Anomalib on the NPU; its
  extra latency is measured with the step timer

## KPIs

- Task success rate on a fixed test set of good and bad blocks, with shifted
  positions and clutter
- Cycle time per block
- Latency per inference step, per device (CPU, GPU, NPU)
- Power and thermal headroom during a run

Order of work: first make the loop work, then improve detection, then
optimise speed against precision.
