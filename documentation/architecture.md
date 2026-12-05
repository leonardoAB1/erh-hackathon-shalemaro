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
