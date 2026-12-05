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

Station laptop: `bash scripts/setup_station.sh`. Your own laptop:
`bash scripts/setup_client.sh <station-host> <station-user>`. Details in
[documentation/setup.md](documentation/setup.md).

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
- [documentation/setup.md](documentation/setup.md): one-command setup of the
  station and your own laptop, links to every official guide
- [Data and backup](documentation/setup.md#data-and-backup): where recordings,
  depth and logs live on the station, and their Hugging Face backup
  [shalemaro-erh/shalemaro-data](https://huggingface.co/datasets/shalemaro-erh/shalemaro-data)
