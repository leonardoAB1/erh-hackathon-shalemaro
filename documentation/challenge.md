# Challenge

Intel Physical AI Challenge at European Robotics House (ERH), organised by
EuroTech Federation with Ignite Next, Intel, EIII and ESRA. Cloud compute
from Modal.

## Brief

Build an end-to-end Physical AI solution for robotic defect detection and
intelligent manipulation with Intel Physical AI Studio, Anomalib and
OpenVINO.

- Combine vision-language-action (VLA) capabilities from Physical AI Studio
  with Anomalib visual anomaly and defect detection
- The robot perceives objects, identifies defects, reasons about the required
  action and executes the manipulation task
- Optimise and deploy on Intel Core Ultra Series 3 with OpenVINO, using CPU,
  GPU and NPU
- Primary task: tell acceptable ("perfect") from anomalous ("defective")
  objects, then sort or otherwise respond by the rules given at kickoff
- Closed loop: perceive, detect, reason, act, optimise, demonstrate

## Technical expectations

1. **Perception and defect detection.** Anomalib on images of the workspace.
   The defect output reaches the policy as a structured signal: label, score
   or localised region
2. **VLA reasoning and task planning.** Physical AI Studio builds the
   VLA-driven flow: it reads the task instruction and the perception result
   and produces the action intent for the robot controller
3. **SO-101 robot execution.** Turn the action into motion: grasping,
   sorting or other manipulation
4. **OpenVINO optimisation.** Model conversion, precision, graph
   optimisation, pre- and post-processing, device choice, end-to-end latency
5. **Core Ultra Series 3 deployment.** Use NPU, GPU and CPU by workload and
   operator support while keeping robot control responsive
6. **Closed-loop demonstration.** Image acquisition, detection, reasoning and
   action in one run, then a short explanation of the architecture and the
   optimisation choices

## Judging

| Criterion | Points | What judges look at |
|-----------|--------|---------------------|
| Task success rate | 25 | Accuracy, cycle time, robustness to shifted objects and clutter |
| Intel tech integration | 25 | Offloading to NPU/iGPU, deployment with OpenVINO and the Robotics AI Suite |
| System efficiency | 25 | Latency per inference step, thermal headroom, power on Core Ultra |
| Creativity and presentation | 25 | Original ideas beyond the baseline, product presentation |
| Total | 100 | |

## Hardware per station

- Intel Core Ultra laptop
- SO-101 arm: leader and follower, wrist camera
- Intel RealSense D415 depth camera and a 4K webcam
- Camera desk mounts, USB hub, Lego blocks, bowls

Software installed as part of the challenge: Physical AI Studio and Anomalib.

## Organiser notes

From the [ERH 2026 guide](https://github.com/open-edge-platform/physical-ai-studio/blob/erh2026/ERH2026.md):

- Objects are tabletop items such as Duplo bricks; objects, defects and
  sorting rules are announced at kickoff
- Cameras: overhead, wrist and a second external camera
- Studio trains ACT, SmolVLA and Pi0.5; VLA training runs on Modal GPUs, USD
  100 credit per participant, jobs bill until stopped, 24 h limit per job
- Anomaly models are small enough to train on the laptop's Intel GPU (XPU)
- Judges want measured latency, power and temperature, not claims
- Build in a way to stop the arm safely

## Links

Setup steps and the full link list: [setup.md](setup.md). Shared by the
organisers at kickoff:

- [Physical AI Studio, `erh2026` branch](https://github.com/open-edge-platform/physical-ai-studio/tree/erh2026):
  the version for this event
- [Robotics AI Suite](https://github.com/open-edge-platform/robotics-ai-suite)
- [Anomalib](https://github.com/open-edge-platform/anomalib)
- [Open Edge Platform](https://github.com/open-edge-platform)

## Schedule and venue

- J Floor, Josefstrasse 206, 8005 Zurich
- Friday 4 December: check-in by 18:00, kickoff
- Hacking runs through the night; the venue stays open
- Sunday 6 December: demos, judging and awards, end at 19:00
- Prizes: EUR 5000, 3000 and 2000
