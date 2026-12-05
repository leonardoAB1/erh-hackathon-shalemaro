# Station laptop setup

The station laptop (Ubuntu 26.04) does all compute: cameras, arm, training,
inference. The team works on it over SSH.

## 1. At the laptop, once

```
git clone https://github.com/leonardoAB1/erh-hackathon-shalemaro.git
cd erh-hackathon-shalemaro
bash scripts/setup_laptop.sh
sudo systemctl restart systemd-logind
```

The script installs the SSH server and tmux, stops sleep and lid suspend,
gives your user access to the serial ports and cameras, and lists the arms,
cameras and OpenVINO devices. Log out and in again for the group change.

Keep the laptop on the charger.

## 2. Network: Tailscale

Venue Wi-Fi often blocks traffic between devices and changes addresses. Use
Tailscale on the laptop and on every team member's machine
([install guide](https://tailscale.com/download/linux)):

```
sudo tailscale up
tailscale ip -4
```

Share the laptop with the team in the Tailscale admin page, then connect with
the Tailscale name or address.

## 3. Access for each team member

Add each public key to `~/.ssh/authorized_keys` on the laptop. Connect with
agent forwarding, so pushes to GitHub use your own key:

```
ssh -A <user>@<laptop>
```

On your own machine, a `~/.ssh/config` entry saves typing:

```
Host shalemaro
    HostName <tailscale-name>
    User <user>
    ForwardAgent yes
```

## 4. Your worktree and git identity

Each person works in their own worktree (see `AGENTS.md`). Set your author
in it so commits show who made them:

```
cd ~/erh-hackathon-shalemaro
git config extensions.worktreeConfig true
git worktree add -b feat/N-topic worktrees/feat/N-topic main
cd worktrees/feat/N-topic
git config --worktree user.name "Your Name"
git config --worktree user.email "<id>+<login>@users.noreply.github.com"
cd code && pixi install
```

## 5. Long jobs and web interfaces

- Run training and anything long inside tmux, so it survives a dropped
  connection: `tmux new -s train`, detach with `Ctrl+b d`, back with
  `tmux attach -t train`
- Forward a web interface (Physical AI Studio) to your browser:
  `ssh -L 8000:localhost:8000 shalemaro`, then open `http://localhost:8000`.
  Use the port the tool prints
- VS Code: Remote-SSH extension, host `shalemaro`

## 6. Checks

| Check | Command | Expect |
|-------|---------|--------|
| Arms | `ls /dev/ttyACM*` | two devices |
| Cameras | `ls /dev/v4l/by-id/` | top, side, wrist |
| Inference devices | `python -c "import openvino as ov; print(ov.Core().available_devices)"` | `CPU`, `GPU`, `NPU` |

Refer to cameras by their `/dev/v4l/by-id/` path, never `/dev/videoN`: the
numbers change when a cable is replugged. If `NPU` or `GPU` is missing, ask
the Intel engineers for the NPU driver or the GPU compute runtime.

## 7. Cloud training

For Modal GPUs, set the token on the laptop with `modal token set`. Never
commit it.

## Safety

Over SSH nobody sees the arm. No policy run or teleoperation without a person
at the station (see `AGENTS.md`).
