# erh-hackathon-shalemaro

Team shalemaro at the Intel Physical AI Challenge, European Robotics House,
Zurich, 4 to 6 December 2026.

An SO-101 arm picks Lego blocks, an Anomalib model on the inspection camera
tells perfect from defective ones, and the arm sorts each block into its
bowl. Everything runs on an Intel Core Ultra laptop through OpenVINO, split
across NPU, GPU and CPU.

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

## Quick start

```
cd code
pixi install
pixi run test
```

## Read next

- [AGENTS.md](AGENTS.md): rules for everyone working here, human or agent
- [documentation/challenge.md](documentation/challenge.md): brief, judging,
  hardware, schedule, links to Physical AI Studio and Anomalib
- [documentation/architecture.md](documentation/architecture.md): loop,
  cameras, KPIs
- [documentation/so101-setup.md](documentation/so101-setup.md): arm setup
  and the motor ID fix
- [documentation/laptop-setup.md](documentation/laptop-setup.md): station
  laptop setup for remote work over SSH
