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
connect** (see [Modal setup](#modal-setup)), and a read-only token in
**Settings > General > Hugging Face**.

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
3. Intel drivers, if the check shows only `CPU`: install Intel Edge Pack
   ([guide](https://docs.openedgeplatform.intel.com/dev/platform-software/edge-pack/get-started.html)),
   then reboot. Download `edgepack-installer` and `edgepack-installer.sha256`
   from the [latest release](https://github.com/open-edge-platform/edge-pack/releases), then:

   ```
   sha256sum -c edgepack-installer.sha256
   chmod +x edgepack-installer
   sudo ./edgepack-installer install base-standard
   ```

   After the reboot OpenVINO lists `CPU`, `GPU` and `NPU`
4. Modal for GPU training: see [Modal setup](#modal-setup)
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

```
~/shalemaro-data/
  studio/                       Physical AI Studio (STORAGE_DIR in its .env)
    datasets/<dataset id>/        episodes: parquet data, colour videos, meta
    data/physicalai.db            projects, cameras, datasets
    logs/                         app, training, inference logs
    models/  snapshots/  robots/  cache/ (cache is not backed up)
  depth/                        see Depth recording
    <serial>/depth-<time>.npz     raw depth, one file per minute
    <dataset>/episode_<n>_<serial>.npz   depth linked to saved episodes
    recording_events.jsonl        episode start, save and discard
  monitor/                      energy, temperature, load, inference steps,
                                per-block trials
  system/journal-<time>.log.gz  system log since the previous export
```

Studio's dataset id is in its database and in Studio's dataset page; the
linked depth uses the dataset's name.

`scripts/studio.sh` starts the backup with Studio: every 10 minutes the folder
is uploaded to the public Hugging Face dataset
[shalemaro-erh/shalemaro-data](https://huggingface.co/datasets/shalemaro-erh/shalemaro-data)
in the team's Hugging Face organization (`SHALEMARO_HF_REPO`, set by
`scripts/studio.sh`). Anyone can read it, logs included, so tokens and
passwords never go in `~/shalemaro-data`. Members of the `shalemaro-erh`
organization on Hugging Face can write to it.
Only changed files are uploaded; caches stay out.

Once per station, log in with a fine-grained Hugging Face token
([tokens](https://huggingface.co/settings/tokens)) with write access to the
repos of the `shalemaro-erh` organization:

```
cd ~/erh-hackathon-shalemaro/code
pixi run hf auth login
```

On a new or reinstalled station, get everything back before starting Studio:

```
SHALEMARO_DATA_DIR=~/shalemaro-data SHALEMARO_HF_REPO=shalemaro-erh/shalemaro-data \
    pixi run restore
```

Back up right now, for example before a risky change:
`pixi run backup --once`.

## Depth recording

Studio records colour only. The two RealSense cameras also measure depth, which
the depth recorder saves next to Studio's recordings:

- In Studio, the RealSense cameras (inspect camera, overhead cam) have their
  output set to **both** (colour and depth)
- `scripts/patch_studio_depth.py`, run by `setup_station.sh`, lets Studio's
  camera publisher put the aligned depth into its frame transport. Studio
  itself only reads colour. `--revert` restores the original
- `scripts/studio.sh` starts `shalemaro.perception.depth_recorder` with
  Studio's Python. Whenever Studio has a RealSense camera open, it saves depth
  at 5 fps to `~/shalemaro-data/depth/<serial>/depth-<time>.npz`, one file per
  minute: `depth` (uint16, millimetres, aligned to the colour image),
  `monotonic_ns` (the station's monotonic clock, the same clock Studio stamps
  frames with), `wall_ns`, `sequence`

- `scripts/patch_studio_events.py`, also run by `setup_station.sh`, makes
  Studio append every episode start, save and discard with the station clock
  to `~/shalemaro-data/depth/recording_events.jsonl`. With it, the recorder
  saves depth only while an episode is being recorded. It takes effect after
  Studio's backend restarts

`scripts/studio.sh` also starts the link step in the `link` window: after new
episodes, once no Studio session is open (Studio copies episodes into the
dataset when a session closes), it links them on its own and skips episodes
already linked. To run it by hand:

```
cd ~/erh-hackathon-shalemaro/code
SHALEMARO_DATA_DIR=~/shalemaro-data PYTHONPATH=. \
    ~/physical-ai-studio/application/backend/.venv/bin/python \
    -m shalemaro.perception.depth_link
```

It writes `depth/<dataset>/episode_<index>_<serial>.npz` with `depth`,
`frame_index` (the episode frame each depth frame belongs to) and
`monotonic_ns`. Episodes are matched by order and checked by length; a
mismatch is reported and skipped. While the recorder is attached, a camera
stays open after Studio closes it.

## Operator HMI

One process runs the cycle state machine and serves the operator screen on
http://localhost:8000: the station map, the three cameras as MJPEG and the
performance panel. Ctrl+C sends an emergency stop.

On a laptop, with no hardware (fake cell, cameras and metrics):

```
cd code
pixi run hmi --fake
pixi run hmi-build   # the web app, once; without it a placeholder page shows
```

On the station, with Studio's Python, which already has fastapi, uvicorn,
opencv, openvino and Studio's camera transport:

```
scripts/hmi.sh            # real cell, through Studio
scripts/hmi.sh --fake     # fake cell on the station screen
```

### Bring-up of the real cell (M0)

With a person at the station for every step that moves the arm:

1. `scripts/studio.sh` starts Studio, the monitor, the backup and the depth
   recorder. Apply `scripts/patch_studio_targets.py` once (see below)
2. Teach the two poses. In the Studio UI, teleoperate the follower to the
   pose with the leader arm, then close that Studio page: the follower
   holds with torque on. Then print the joints:

   ```
   scripts/teach.sh --name home
   scripts/teach.sh --name inspect
   ```

   Paste each `[poses.<name>]` table into `code/station.toml` in place of
   the placeholder table (the skills refuse a pose with
   `placeholder = true`). It only reads the joints, and needs no HMI
   running. `home` is the safe park pose; `inspect` holds the block in
   front of the inspect camera, where the learned pick also ends
3. Hand-eye calibration: `~/shalemaro-data/calibration.json`, with the
   robot base in world. It is fitted offline from recorded episodes with
   the gripper tag, no arm motion (`shalemaro.perception.handeye_tag`,
   #107): `extract`, then `fit --check`, then `fit --save`; details in its
   docstring. A fit from 6 Dec is on the station at
   `~/shalemaro-tmp/he2/out/calibration.json`: copy it to
   `~/shalemaro-data/calibration.json` and (re)start the HMI, which reads
   it at start. It is good to about 1 cm, so first do a hover test: an IK
   approach that stops 3 to 5 cm above a brick, and check the offset by
   eye before any full grasp. Without it the IK pick and IK place report
   "no hand-eye calibration" and the run holds; the learned pick still
   runs
4. Stop any Studio page on the robot, then `scripts/hmi.sh` and open
   http://localhost:8000. Check the cameras, the survey overlay and an
   inspection first, then Step through one cycle, then Start

For the success rate, tell the HMI what is in the pick area: start it with
`scripts/hmi.sh --truth bad` (or `good`), or write `good` or `bad` to
`~/shalemaro-data/monitor/truth.txt` (read every cycle, so a batch can
change without a restart). Each placed block then adds a row to
`trials.csv`; without a truth only `cycles.csv` is written.

After an emergency stop, Reset opens the Studio session again and reloads
the learned pick; if Studio cannot be reached, the run stays aborted with
an alarm and Reset can be pressed again.

A brick with no exported model on the inspect camera, and no
`[inspect] default_brick` model either, is treated as unsure: the operator
is asked (or the auto rule sorts it), instead of faulting the run.

- Cameras are extra readers of Studio's shared-memory streams: `overhead`
  is RealSense 243622060230, `inspect` is RealSense 243622060154, `gripper`
  is the USB camera Studio names by its index (`UVCCamera/10`). If the
  index changes, override it in `code/station.toml`:
  `[cameras]` `gripper = "physicalai/camera/UVCCamera/<index>/frame"`. A
  string value names a camera's service; a table such as
  `[cameras.overhead]` holds its `serial` (which also names its RealSense
  service and the depth stream) and its `intrinsics`.
  While the HMI is attached, a camera stays open after Studio closes it
- Metrics come from the monitor folder: the newest `monitor-*.csv`,
  `steps.csv`, `cycles.csv` and `trials*.csv`. Keep `pixi run monitor`
  running (`scripts/studio.sh` does)

## Studio bridge: the HMI drives the arm through Studio

Studio owns the arm and the cameras. The HMI does not open the serial port
itself: it holds one Studio runtime session
(`ws://localhost:7860/api/projects/<project>/runtime/ws`) for the whole run,
through `shalemaro.policy.studio.StudioSession`. That session claims the
robot and the cameras, so **while the HMI runs, the Studio UI must not hold
a session on the same robot** (no Studio page on the robot's runtime,
recording or teleoperation). Close those pages before starting the HMI, and
stop the HMI before using them again.

The learned skills (`ActPolicySkill`) load a model with `load_model` and run
it with `set_control`. The classical skills (`StudioArm`) need a control
Studio does not have, added by `scripts/patch_studio_targets.py`:

- a `targets` control: the follower moves towards joint targets at most
  `max_step` per tick
- a `set_targets` command for it
- a `release_torque` command: torque off on the follower. Only on an
  explicit request, never as part of the emergency stop: the arm goes limp
  and falls. It stays limp until the environment is loaded again

`setup_station.sh` applies it. To apply it by hand, at the station, with
Studio's backend stopped:

```
cd ~/erh-hackathon-shalemaro
git pull
python3 scripts/patch_studio_targets.py ~/physical-ai-studio
# then start Studio again (scripts/studio.sh)
```

It prints which files it patched, or `Already patched`. If Studio's code
changed, it stops with "Studio's code changed" and touches nothing. To undo,
and always before updating Studio:
`python3 scripts/patch_studio_targets.py ~/physical-ai-studio --revert`.

**Emergency stop** (`shalemaro.policy.studio.emergency_stop`) closes the
session socket at once. It does not queue behind commands already sent.
Studio tears the session down: it stops the running control and disconnects
the follower, whose SO-101 driver holds the measured position with torque on.
The arm stops where it is and stays up. Torque is deliberately left on,
because a limp SO-101 falls onto the table along with whatever it holds.
`release_torque` is a separate, explicit step on a live session, for when a
person wants the arm limp. Park it low or keep a hand under it first.

Studio's teardown waits for a session command that is already running. A
`load_model` or `load_environment` in progress would therefore delay the stop
by seconds. For that reason the bridge refuses loads (`BusyError`) while a
control drives the arm, and the learned skill never loads a model during a
run: models are loaded with `ActPolicySkill.prepare()` while idle. The arm's
power switch is the last resort.

Find the ids the HMI needs (project, saved environment, model) over Studio's
REST API, with the helpers in `shalemaro.policy.studio`:

```
curl -s localhost:7860/api/projects                       # id, name
curl -s localhost:7860/api/projects/<project>/environments  # saved ones
curl -s localhost:7860/api/projects/<project>/models        # id, backends
```

### Pick model and its latency per device

The learned pick model is `pick_model` in `[studio]` of `code/station.toml`:
`ACT` (trained on Modal on `pick-demos`), with `smolvla-ft` and
`SmolVLA-h100gpu` as the alternatives. To see which models have an OpenVINO
export and time each IR on CPU, GPU and NPU (read only, the arm does not
move), from `code/` with Studio's Python:

```
PY=~/physical-ai-studio/application/backend/.venv/bin/python
PYTHONPATH=. $PY -m shalemaro.bench.policies list
PYTHONPATH=. $PY -m shalemaro.bench.policies bench --model ACT
```

`bench` logs every run to `steps.csv` and prints a markdown table to paste
into `documentation/architecture.md`. It times one forward pass of the
network, not a whole control step.

## Offline depth extraction

Use the overhead depth recording and the RGB-depth alignment manifest. Build a
reference from ten depth samples with the taped workspace visibly empty in the
matched RGB frames. Mark the four outside corners of the black-tape outline in
perimeter order on a reference RGB frame. Use RGB pixel coordinates with the
origin at the upper left. The depth is aligned to that image grid.

For the recorded `pick-demos` camera pose, run from `code/` with `ffmpeg` and
`ffprobe` available. Set `depth_data` to the absolute path of the gitignored
dataset root shared by your worktrees.

```bash
mkdir -p "$depth_data/depth/extraction"
pixi run python -m shalemaro.perception.depth_replay reference \
    "$depth_data/depth/pick-demos/episode_033_243622060230.npz" \
    "$depth_data/depth/extraction/tape-reference.npz" \
    --samples 107 108 109 110 111 112 113 114 115 116 \
    --tape-corners 286 205 427 128 530 208 380 303

pixi run python -m shalemaro.perception.depth_replay replay \
    "$depth_data/depth/pick-demos-alignment.json" \
    "$depth_data/depth/extraction/tape-reference.npz" \
    "$depth_data/depth/extraction/tape-replay" --data-root "$depth_data" \
    --height-mm 12 --min-area 400
```

The command writes a preview MP4 and JSONL detections into a new directory.
Yellow outlines the tape and cyan marks candidates. Each JSONL record includes
the zero-based RGB and preview frame indices. The preview plays depth samples
at 5 fps. Add `--episode N` to replay one episode, or repeat it for a subset.
Rebuild the reference and mark the corners again if the overhead camera moves.

Height is the median change in depth along the camera axis. A hand or gripper
inside the tape can also produce a candidate. Touching objects can form one
region.

## Modal setup

Studio trains on Modal GPUs through one training target, `shalemaro-modal`,
in the Modal workspace `leonardo-acha` (environment `main`).

1. **Account**: log in at [modal.com](https://modal.com). Modal asks for a
   card to verify the account (USD 0.50, refunded) before it releases any
   credit, the hackathon credit included
2. **Credit**: redeem it with the
   [Modal credit form](https://modal.fillout.com/t/qMXCmRGseUus) and the code
   from the team chat (never in this repo). The form asks for the workspace
   name, exactly as Modal shows it top left (case sensitive)
3. **Spending limit**: in Modal **Settings > Usage / Billing**, set a budget
   (for example USD 0 beyond the credit), so the card is never charged
4. **Token on the station**, as the user that runs Studio:

   ```
   uvx --python 3.13 --from 'modal[api-proxy-support]>=1.6.3,<2' modal setup
   ```

   Open the printed link in any browser, log in with the account that has
   the credit, approve. The token lands in `~/.modal.toml`
5. **Hugging Face secret**: SmolVLA and Pi0.5 download weights from the Hub
   on Modal. Create the Modal secret `huggingface` with key `HF_TOKEN`
   before deploying, at [modal.com/secrets](https://modal.com/secrets) or on
   the station:

   ```
   modal secret create huggingface HF_TOKEN=$(cat ~/.cache/huggingface/token)
   ```

6. **Deploy**: in Studio **Settings > Training Targets > Modal Provider >
   Deploy and connect**, name `shalemaro-modal`, Hugging Face secret
   `huggingface`. The first image build takes a few minutes; the target then
   shows as healthy. The secret is fixed at deploy time: to add or change it,
   deploy a new target and remove the old one

Deploying costs cents (image build); an idle target costs nothing. Billing
runs only while a training job runs, up to 24 h per job.

Switch the station to another person's Modal account (when credit runs low):
run `modal setup` again with their login, or `modal profile list` and
`modal profile activate <name>` for an account already set up; then deploy a
target in their workspace.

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
