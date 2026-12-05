# Setup

The station laptop (Ubuntu 26.04) does all compute: cameras, arm, training,
inference. Everyone works on it over SSH from their own laptop.

## Quick start

Station laptop, once, at the laptop:

```
git clone https://github.com/leonardoAB1/erh-hackathon-shalemaro.git
cd erh-hackathon-shalemaro
bash scripts/setup_station.sh
# log out and in again (device access)
sudo tailscale up --ssh --advertise-tags=tag:station --hostname=shalemaro
uvx --python 3.13 --from 'modal[api-proxy-support]>=1.6.3,<2' modal setup
bash scripts/studio.sh                  # Studio UI on localhost:3000
```

In Studio: **Settings > Training Targets > Modal Provider > Deploy and
connect**, and a read-only token in **Settings > General > Hugging Face**.

Your own laptop, after accepting the `shalemaro-erh` GitHub invite, installing
Tailscale and running `sudo tailscale up` (sign in with GitHub, pick
`shalemaro-erh`):

```
git clone https://github.com/leonardoAB1/erh-hackathon-shalemaro.git
cd erh-hackathon-shalemaro
bash scripts/setup_client.sh shalemaro <station-user>
ssh shalemaro                           # Studio on localhost:3000
```

VS Code: Remote-SSH, host `shalemaro`. Details for each step follow below.

## Station laptop, at the laptop, once

```
git clone https://github.com/leonardoAB1/erh-hackathon-shalemaro.git
cd erh-hackathon-shalemaro
bash scripts/setup_station.sh
```

The script installs, and skips what is already there:

- SSH server and tmux
- never sleeps, locks or blanks: lid close, suspend key and idle are
  ignored; USB autosuspend (arms and cameras dropping out) and Wi-Fi power
  saving are off
- access for your user to the arms, cameras, USB and GPU
- Tailscale, uv, pixi, Node.js 24
- Physical AI Studio on the `erh2026` branch in `~/physical-ai-studio`, with
  its backend (`--extra xpu`) and UI dependencies
- Anomalib with OpenVINO and XPU in its own environment, `~/anomalib-env`, as
  the organisers ask (its PyTorch must not clash with Studio's)
- this repo's pixi environment

It ends with a hardware check: arms, cameras, OpenVINO devices.

Then, by hand:

1. Log out and in again, for access to the arms and cameras
2. Join the team tailnet as the station (see [Team tailnet](#team-tailnet)):
   `sudo tailscale up --ssh --advertise-tags=tag:station --hostname=shalemaro`
3. Intel drivers, if the check shows no `GPU` or `NPU`: follow the
   [Intel Edge Pack guide](https://docs.openedgeplatform.intel.com/dev/platform-software/edge-pack/get-started.html)
4. Modal (GPU training, USD 100 credit per participant): redeem your credit
   with the [Modal credit form](https://modal.fillout.com/t/qMXCmRGseUus)
   and the code shared in the team chat (never in this repo), then, as the
   user that runs Studio:
   `uvx --python 3.13 --from 'modal[api-proxy-support]>=1.6.3,<2' modal setup`,
   then in Studio **Settings > Training Targets > Modal Provider > Deploy and
   connect**. Running jobs keep billing even with Studio closed
5. Hugging Face read-only token in Studio **Settings > General > Hugging
   Face** (needed for SmolVLA and Pi0.5)

Start Physical AI Studio in the background:

```
bash scripts/studio.sh
```

UI on http://localhost:3000, backend on port 7860. `tmux attach -t studio` to
see the logs, `tmux kill-session -t studio` to stop.

Keep the laptop on the charger.

## Monitoring

`scripts/studio.sh` also starts the system monitor, so data is recorded from
the first minute. It writes to `monitor/` in the data folder (see
[Data and backup](#data-and-backup)):

- `monitor-<start>.csv`, one row per second: energy and power per RAPL domain
  (package, cores, GPU), temperatures, CPU load and frequency, GPU frequency,
  NPU busy share, memory
- `steps.csv`, one row per timed inference step, from code wrapped in
  `shalemaro.bench.timing.step(model, device, precision)`
- `trials.csv`, one row per handled block, from
  `shalemaro.bench.trials.log_trial`

Run it alone with `pixi run monitor` in `code/`. Print the KPIs for a run:

```
pixi run summary --since 2026-12-05T14:00 --until 2026-12-05T15:00
```

Times are UTC. Set `SHALEMARO_DATA_DIR` to the main folder's `data/` to share
one log folder across worktrees. RAPL energy needs the udev rule from
`setup_station.sh`; without it the monitor runs and leaves out energy.

## Data and backup

Nothing worth keeping depends on the station's disk. All data lives in one
folder, `~/shalemaro-data` (`SHALEMARO_DATA_DIR`):

- `studio/`: Physical AI Studio's datasets, models, snapshots and database
  (`STORAGE_DIR` in Studio's `.env`, set by `setup_station.sh`)
- `monitor/`: the monitoring logs

`scripts/studio.sh` starts the backup with Studio: every 10 minutes the folder
is uploaded to the private Hugging Face dataset
[leonardoAB/shalemaro-data](https://huggingface.co/datasets/leonardoAB/shalemaro-data)
(the default `<HF user>/shalemaro-data` of the logged-in account; set
`SHALEMARO_HF_REPO` to use another).
Only changed files are uploaded; caches stay out.

Once per station, log in with a Hugging Face **write** token
([tokens](https://huggingface.co/settings/tokens)):

```
cd ~/erh-hackathon-shalemaro/code
pixi run hf auth login
```

On a new or reinstalled station, get everything back before starting Studio:

```
SHALEMARO_DATA_DIR=~/shalemaro-data pixi run restore
```

Back up right now, for example before a risky change:
`pixi run backup --once`.

## Modal plan

Four participants with USD 100 each: about USD 400 of GPU time. Time, not
money, is the limit this weekend.

- **Pick the GPU that returns fastest.** ACT is small (a few dollars on an
  A10G, maybe trainable on the laptop's Intel GPU); SmolVLA is about USD 10
  to 20 per run on an A100; Pi0.5 on an H100 for several hours is the only
  real cost. Anomalib trains on the laptop's Intel GPU, no credit needed.
  [Prices](https://modal.com/pricing)
- **Run experiments in parallel.** Studio uses one Modal account at a time:
  it trains the main line (ACT pick, sort good, sort bad) while a second
  account trains SmolVLA on the same data, so ACT against a small VLA is
  decided with numbers. When an account runs low, switch Studio to the next
  person with `modal setup`
- **Deploy early, test small.** The first image build takes minutes: deploy
  today, then train on about 10 episodes to check record, upload, train,
  export and run before recording the full dataset
- **Protect the credit.** Jobs bill until stopped, even with Studio closed,
  for up to 24 h. Name jobs after person and experiment, and check the
  dashboard before sleeping. Record at a resolution that is good enough: the
  upload goes over venue Wi-Fi
- **Log every job.** Cost and duration per job feed the training cost KPI

Order: redeem credits, deploy, smoke test, record, train ACT and SmolVLA in
parallel, Pi0.5 only once the loop works.

## Team tailnet

All machines meet on the Tailscale network (tailnet) `shalemaro-erh`, tied to
the GitHub organization of the same name. Venue Wi-Fi does not matter: the
station and your laptop find each other on any network.

- **Who can join:** members of the
  [shalemaro-erh](https://github.com/shalemaro-erh) GitHub organization. An
  admin invites by GitHub username
- **What anyone reaches:** only devices tagged `tag:station`, admins
  included. No laptop can open a connection to another laptop, and the
  station cannot open one to a laptop. Admins only manage the tailnet
- **SSH:** Tailscale SSH into the station. The tailnet login decides who gets
  in: no SSH keys to collect, and it works on venue networks that block SSH,
  since all traffic runs inside the tailnet
- **Policy:** [tailscale-policy.hujson](tailscale-policy.hujson), the copy of
  the live policy in the admin console (Access controls)

Join from your laptop (about 5 minutes):

1. Accept the invite at https://github.com/orgs/shalemaro-erh/invitation
2. Install [Tailscale](https://tailscale.com/download)
3. `sudo tailscale up`, sign in with GitHub, pick **shalemaro-erh** (not
   your personal account). On macOS or Windows, log in the same way in the
   Tailscale app
4. `tailscale status` lists `shalemaro` once the station is up

Connect to the station, no SSH key needed:

```
ssh <station-user>@shalemaro
```

Open Physical AI Studio in your own browser at http://localhost:3000:

```
ssh -L 3000:localhost:3000 -L 7860:localhost:7860 <station-user>@shalemaro
```

Only the station is reachable; nobody can reach your laptop.

Join the station (an admin runs this, since only admins may tag):

```
sudo tailscale up --ssh --advertise-tags=tag:station --hostname=shalemaro
```

Tagged devices have no key expiry, so the station stays reachable all
weekend.

Already on another tailnet: `tailscale switch --list` shows your accounts,
`tailscale switch shalemaro-erh.org.github` moves to the team one.

## Your own laptop

Linux or macOS:

```
git clone https://github.com/leonardoAB1/erh-hackathon-shalemaro.git
cd erh-hackathon-shalemaro
bash scripts/setup_client.sh shalemaro <station-user>
```

It creates an SSH key if you have none (used for GitHub pushes through agent
forwarding; the station itself needs no key) and adds a `shalemaro` entry to `~/.ssh/config` with
agent forwarding and the Studio ports forwarded. Join the team tailnet first
(see [Team tailnet](#team-tailnet)).

Windows: install [Tailscale](https://tailscale.com/download) and VS Code with
the Remote-SSH extension, and add the same `shalemaro` entry by hand to
`C:\Users\<you>\.ssh\config`:

```
Host shalemaro
    HostName shalemaro
    User <station-user>
    ForwardAgent yes
    LocalForward 3000 localhost:3000
    LocalForward 7860 localhost:7860
```

Then `ssh shalemaro` and open http://localhost:3000 for Studio. In VS Code,
connect to host `shalemaro`.

## Working on the station

Each person works in their own worktree (see `AGENTS.md`) and sets their
author in it, so commits show who made them. Your GitHub key comes along
through agent forwarding, so pushes are yours:

```
cd ~/erh-hackathon-shalemaro
git config extensions.worktreeConfig true
git worktree add -b feat/N-topic worktrees/feat/N-topic main
cd worktrees/feat/N-topic
git config --worktree user.name "Your Name"
git config --worktree user.email "<id>+<login>@users.noreply.github.com"
cd code && pixi install
```

- Run training and anything long inside tmux: `tmux new -s train`, detach
  with `Ctrl+b d`, back with `tmux attach -t train`
- Anomalib: `source ~/anomalib-env/bin/activate`
- Refer to cameras by their `/dev/v4l/by-id/` path, never `/dev/videoN`

| Check | Command | Expect |
|-------|---------|--------|
| Arms | `ls /dev/ttyACM*` | two devices |
| Cameras | `ls /dev/v4l/by-id/` | overhead, external, wrist |
| Inference devices | `~/anomalib-env/bin/python -c "import openvino as ov; print(ov.Core().available_devices)"` | `CPU`, `GPU`, `NPU` |

Over SSH nobody sees the arm. No policy run or teleoperation without a person
at the station (see `AGENTS.md`).

## Links

Physical AI Studio (`erh2026` branch):

- [ERH 2026 challenge guide](https://github.com/open-edge-platform/physical-ai-studio/blob/erh2026/ERH2026.md):
  the organisers' step-by-step guide
- [Installation](https://github.com/open-edge-platform/physical-ai-studio/blob/erh2026/application/docs/01-installation.md)
- [Getting started](https://github.com/open-edge-platform/physical-ai-studio/blob/erh2026/application/docs/03-getting-started.md):
  project, robots, cameras
- [Environment setup](https://github.com/open-edge-platform/physical-ai-studio/blob/erh2026/application/docs/04-environment-setup.md)
- [Recording datasets](https://github.com/open-edge-platform/physical-ai-studio/blob/erh2026/application/docs/05-recording-datasets.md)
- [Training policies](https://github.com/open-edge-platform/physical-ai-studio/blob/erh2026/application/docs/06-training-policies.md)
- [Remote training (Modal)](https://github.com/open-edge-platform/physical-ai-studio/blob/erh2026/application/docs/07-remote-training.md)
- [Deploying model policies](https://github.com/open-edge-platform/physical-ai-studio/blob/erh2026/application/docs/08-deploying-model-policies.md)
- [Library and supported policies](https://github.com/open-edge-platform/physical-ai-studio/blob/erh2026/library/README.md)
- [Hugging Face integration](https://github.com/open-edge-platform/physical-ai-studio/blob/erh2026/application/backend/docs/huggingface_integration.md)
- [Docker setup](https://github.com/open-edge-platform/physical-ai-studio/blob/erh2026/application/docker/README.md):
  alternative to the native install

Detection, runtime, optimisation:

- [Anomalib](https://github.com/open-edge-platform/anomalib),
  [documentation](https://anomalib.readthedocs.io/en/latest/),
  [example notebooks](https://github.com/open-edge-platform/anomalib/tree/main/examples/notebooks)
- [OpenVINO PhysicalAI runtime](https://github.com/openvinotoolkit/physicalai):
  runs exported Studio policies outside the UI,
  [run a policy](https://github.com/openvinotoolkit/physicalai/blob/main/docs/getting-started/run-a-policy.md)
- [Robotics AI Suite](https://github.com/open-edge-platform/robotics-ai-suite)
- [Open Edge Platform](https://github.com/open-edge-platform)
- [Intel Edge Pack drivers](https://docs.openedgeplatform.intel.com/dev/platform-software/edge-pack/get-started.html)

Arm and training:

- [LeRobot SO-101 guide, Linux](https://huggingface.co/docs/lerobot/so101?example=Linux)
- [Modal](https://modal.com), [pricing](https://modal.com/pricing),
  [credit form](https://modal.fillout.com/t/qMXCmRGseUus)

Remote access:

- [Tailscale download](https://tailscale.com/download)
