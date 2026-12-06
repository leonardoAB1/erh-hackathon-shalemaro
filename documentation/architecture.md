# Architecture

## Loop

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
| Overhead | RealSense D415 (243622060230) | Survey: tags, pick area, block poses and colors, depth; policy input |
| Inspect | RealSense D415 (243622060154) | Identify and inspect the held brick |
| Gripper | USB camera on the SO-101 wrist | Policy input for grasping |

Studio owns the cameras and publishes them over shared memory (iceoryx2);
the HMI reads them (`perception/cameras.py`). Serials and intrinsics are in
`[cameras.*]` in `code/station.toml`.

## Models and skills

Every task has candidate models and one active, in `[models.<task>]` of
`code/station.toml` (`shalemaro/models.py`). The operator swaps a model or
its device from the HMI Models card between cycles (`swap_model`,
`set_device`). A model is built the first time it is needed and kept until
it is swapped or released.

| Task | Active | Other candidates | Start pose |
|---|---|---|---|
| `pick` | `depth-pick` | ACT, smolvla-ft, smolvla-ft2, SmolVLA-h100gpu (Studio, GPU), `ik` | `vla_rest` for the Studio models, else `neutral` |
| `place_good`, `place_bad` | `place-bin` | `ik` | `neutral` |
| `pick_fallback` | `ik` | `depth-pick` | none on a takeover |
| `place_fallback` | `ik` | `place-bin` | none on a takeover |
| `anomaly` | fusion IR (GPU) | PatchCore IR (GPU), AnomalyDINO IR (GPU), PatchCore gripper camera (NPU), fusion-torch (CPU worker) | - |

No learned place model exists yet, so place is classical. `depth-pick`
(overhead depth and a taught pick map) and `place-bin` (AprilTag plate and
IK) wrap the scripts in `shalemaro/classical/` and `policy/place_bin.py`
(`policy/classical_skills.py`).

**Takeover.** A learned step runs as `Chain(learned, fallback)` in the
supervisor. The fallback (the active `pick_fallback` / `place_fallback`)
starts in the same tick when the learned skill stalls, a joint nears its
limit, the gripper tag disagrees with FK, the step times out, or the
operator presses Take over. It plans from the arm's current joints, rises
straight up when the tip is low, and skips the grasp when the jaws already
hold the block (`CycleContext.extras`).

**Known start poses.** Every process starts from a known pose. Home goes
to `[cycle] home_pose` (`neutral`: gripper raised, jaws straight down), and
every motion skill first goes to its start pose: the candidate's
`start_pose` (the VLA rest pose `vla_rest` for the Studio models, which
were trained from it), else `[cycle] start_pose` (`neutral`). The pre-move
(`policy/start_pose.py`) is skipped when the arm is already within 10 units
on every body joint, and on a takeover or fallback (a handover, or the
block already grasped): those start from where the arm is. It never moves
the gripper, so a held block stays in the jaws. To the supervisor the
wrapped skill keeps its name, strategy and device; the monitors see the
phase that moves the arm, so the stall window starts again after the
pre-move. It is best effort and never fails a step: no monitor watches
it, and when it errors, has no pose or takes over 6 s, the skill starts
from where the arm is. Home too: neutral (approximate values, refine with
Save pose), then `[cycle] fallback_pose` (`vla_rest`), then it carries on.
Teach a pose with Save pose in the HMI Tests view: it writes the arm's
joints to `poses.toml` in the data folder (`~/shalemaro-data` on the
station), which overrides `station.toml` at start and is used at once by
Home and the pre-moves (`inspect` after a restart).

### Pick policy latency per device

One forward pass of each exported network, measured on the station
(Core Ultra X9 388H, Arc B390 iGPU, AI Boost NPU) on 2026-12-06 with
`shalemaro.bench.policies`, OpenVINO 2026.5, FP32, random inputs, after
warmup. ACT ran 30 timed passes and SmolVLA 15. Inputs: ACT takes the
joint state (6) and three 384x384 images; SmolVLA takes the state, three
512x512 images, a 48-token prompt and 50x32 noise.

| Model | Device | p50 ms | p95 ms | Compile s |
|---|---|---|---|---|
| ACT (`pick-demos`, 15 epochs) | CPU | 59.3 | 62.1 | 0.7 |
| ACT | GPU | 4.1 | 4.1 | 3.5 |
| ACT | NPU | 8.0 | 11.4 | 2.0 |
| smolvla-ft | CPU | 1948.6 | 1980.9 | 4.9 |
| smolvla-ft | GPU | 78.0 | 79.2 | 6.7 |
| smolvla-ft | NPU | does not compile | - | - |

ACT is the active pick model (`[models.pick]` in `code/station.toml`), on
the GPU: 19 times faster than SmolVLA there, and it also runs on the NPU. This
is the network alone, not a whole control step.

## Defect detection

The inspect camera frames the held brick. Identify names the brick from
its color (HSV) and the overhead survey's color; Inspect runs the active
anomaly model and hands the policy layer a `DefectResult` (label, score,
threshold, mask, box, device, latency). Decide looks again once when the
score is within `unsure_band` of the threshold, then asks the operator.
Two detectors are candidates of `[models.anomaly]`, swappable from the HMI:

- **PatchCore / AnomalyDINO**: one OpenVINO IR per brick, trained on good
  crops only (`lego-t1-dataset`), one frame. `[inspect] isolate = true`
  puts the brick on grey and reframes it like those crops; without it, good
  bricks scored as bad (94 % on station frames)
- **Fusion** (Marina): YOLO finds the brick, Anomalib scores its masked
  crop, z-score against `calib.json`; the brick gets the highest z over 5
  gated frames 0.1 s apart (exposure, box at the edge, too small, motion).
  An inspection with no judged frame scores the threshold, so it is unsure.
  The default (`fusion`): both models as OpenVINO IR, in the HMI's Python,
  on the GPU (10.4 ms a frame), switchable to CPU or NPU. `fusion-torch`
  keeps the PyTorch worker under `~/anomalib-env` (CPU, 60 to 70 ms a
  frame). Method, data and calibration:
  [anomaly-detection.md](anomaly-detection.md)

On labeled station recordings (good against defect): fusion AUROC 0.868
on OpenVINO GPU FP16 over 5-frame inspections (2 % good / 31 % defect
flagged at z 2.01), 0.857 on PyTorch (3 % / 37 %), 0.835
on single frames; PatchCore with isolate 0.73 (7 % / 27 %), AnomalyDINO
with isolate 0.70 (14 % / 43 %), both single frames.

### Anomaly detector latency per device

PatchCore and AnomalyDINO IRs of the inspect camera, exported from the
existing checkpoints with `shalemaro.detect.export`, measured on the
station (Core Ultra X9 388H) on 2026-12-06: red_short, FP16, mean of 20
runs after warmup.

| Model | Device | Precision | Input | Mean ms |
|---|---|---|---|---|
| PatchCore red_short | GPU | FP16 | 1x3x256x256 | 6.5 |
| PatchCore red_short | NPU | FP16 | 1x3x256x256 | 77.4 |
| PatchCore red_short | CPU | FP16 | 1x3x256x256 | 79.4 |
| AnomalyDINO red_short | GPU | FP16 | 1x3x252x252 | 3.9 |
| AnomalyDINO red_short | NPU | FP16 | 1x3x252x252 | 47.9 |
| AnomalyDINO red_short | CPU | FP16 | 1x3x252x252 | 74.0 |
| YOLO + AnomalyDINO IR, inspection | GPU | FP16 | 640x480 -> 1x3x640x640, 1x3x256x256 | 10.4 |
| YOLO + AnomalyDINO IR, inspection | GPU | FP32 | 640x480 -> 1x3x640x640, 1x3x256x256 | 9.9 |
| YOLO + AnomalyDINO IR, inspection | NPU | FP16 | 640x480 -> 1x3x640x640, 1x3x256x256 | 23.9 |
| YOLO + AnomalyDINO IR, inspection | CPU | FP16 | 640x480 -> 1x3x640x640, 1x3x256x256 | 99.8 |
| YOLO + AnomalyDINO, PyTorch worker | CPU | FP32 | 640x480 -> 1x3x640x640, 1x3x256x256 | 60 to 70 |

The last five rows are Marina's pipeline per frame (YOLO on the frame, then
AnomalyDINO on the masked crop); one inspection takes 5 frames 0.1 s apart.
GPU FP16 is the default: as fast as FP32 and half the weights
([anomaly-detection.md](anomaly-detection.md), "OpenVINO").

The detector runs on the GPU (`[models.anomaly]` in `code/station.toml`).
The device stays switchable live from the HMI, so the NPU can be shown.
AnomalyDINO exports from each brick's `latest` run (the v0 runs used
background masking, which cannot be exported). Its IR matches the PyTorch
checkpoint within 0.014 in score on 10 test images per brick.

## Defect type

Not implemented yet: the detectors report `unknown`. The plan:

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

## Live app on the station

| Process | Runs on | What |
|---|---|---|
| Studio (`scripts/studio.sh`) | CPU | arm driver, cameras, joint-targets control |
| HMI (`scripts/hmi.sh`, Studio's Python) | CPU | orchestrator, supervisor, perception, FK/IK, registry, web UI on :8000 |
| ACT / SmolVLA | GPU (via Studio) | pick policy |
| Fusion IR (default), PatchCore / AnomalyDINO IR | GPU (CPU, NPU switchable) | anomaly detection |
| Fusion worker (`~/anomalib-env`, `fusion-torch` only) | CPU | Marina's YOLO plus Anomalib in PyTorch |
| Monitor, backup (pixi) | CPU | power, thermals, logs; HF backup |

The CPU runs the logic and the GPU and NPU the models, built only when a
step first needs them. The HMI Tests view runs the calibration check, an
IK hover test and recalibration; `calibration.json` reloads when it
changes. Ctrl+C or STOP stops the arm.

## KPIs

Full list of candidates with reasons: [kpis.md](kpis.md).

- Task success rate on a fixed test set of good and bad blocks, with shifted
  positions and clutter
- Cycle time per block
- Latency per inference step, per device (CPU, GPU, NPU)
- Power and thermal headroom during a run

Order of work: first make the loop work, then improve detection, then
optimise speed against precision.

### Live KPIs and the judging scorecard

The HMI computes the KPIs once a second from the station logs
(`code/shalemaro/hmi/metrics.py`) and scores them per judging criterion
(`code/shalemaro/bench/scorecard.py`). The Performance view shows a ring
per criterion out of 25, the total out of 100, and each KPI against its
target. Each KPI scales linearly from its worst value (0) to its target
(full marks); a criterion is the mean of its measured KPIs times 25. A
KPI without data is not measured and does not count, so a criterion with
no data has no score rather than zero.
Why each KPI was chosen, the ones not picked, where each is measured
and the weekend results: [kpis.md](kpis.md).

Truth has one source: `truth.txt` in the monitor folder, read every
cycle, else `--truth`. The Good, Bad and ? buttons in the Last events card
(`set_truth` command, allowed in every state) write that file and show its
value. Every block logged after a click gets that truth in `trials.csv`; `?`
writes `unknown`, so blocks are not logged as trials.

| Criterion | KPI | Source | Target | Worst |
|---|---|---|---|---|
| Task | Sort success | trials: truth equals bowl | 95 % | 50 % |
| Task | Escape rate | trials: bad blocks called good | 0 % | 20 % |
| Task | Overkill rate | trials: good blocks called bad | 0 % | 30 % |
| Task | Cycle time p50 | cycles.csv, last 20 | 20 s | 60 s |
| Task | First-try grasp | cycles.csv, grasp_attempts 1 | 90 % | 40 % |
| Task | Defect type accuracy | trials with a true type | 90 % | 25 % |
| Intel | Models on GPU/NPU | active learned models | 100 % | 0 % |
| Intel | NPU in use | monitor, NPU busy | 20 % | 0 % |
| Intel | Models on OpenVINO | active learned models, IR | 100 % | 0 % |
| Efficiency | Detector latency p50 | steps.csv, inspect step | 30 ms | 300 ms |
| Efficiency | Package power | monitor, RAPL | 15 W | 45 W |
| Efficiency | Energy per block | power x mean cycle | 300 J | 1500 J |
| Efficiency | Thermal headroom | 100 C TjMax minus package | 30 C | 0 C |
| Creativity | Throughput | cycles.csv | 3 /min | 0.5 /min |
| Creativity | Demonstrations | not measured live yet | 50 | 0 |
| Creativity | Models trained | not measured live yet | 4 | 0 |

Classical (IK) steps are no model and do not count in the model shares.
The detector latency is the whole inspect step as the cell times it,
detector included.
