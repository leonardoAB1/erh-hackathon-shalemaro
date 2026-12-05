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

## KPIs

Full list of candidates with reasons: [kpis.md](kpis.md).

- Task success rate on a fixed test set of good and bad blocks, with shifted
  positions and clutter
- Cycle time per block
- Latency per inference step, per device (CPU, GPU, NPU)
- Power and thermal headroom during a run

Order of work: first make the loop work, then improve detection, then
optimise speed against precision.
