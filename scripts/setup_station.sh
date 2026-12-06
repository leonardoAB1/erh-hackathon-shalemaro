#!/usr/bin/env bash
# One-command setup of the station laptop (Ubuntu 26.04): remote access, the
# required challenge tools and this repo. Run it at the laptop from the repo
# root: bash scripts/setup_station.sh
# Safe to run again: every step skips what is already in place.
set -euo pipefail

STUDIO_DIR="${STUDIO_DIR:-$HOME/physical-ai-studio}"
STUDIO_BRANCH="erh2026"
STUDIO_REPO="https://github.com/open-edge-platform/physical-ai-studio.git"
ANOMALIB_ENV="${ANOMALIB_ENV:-$HOME/anomalib-env}"
NODE_MAJOR="24"
NVM_VERSION="v0.40.3"
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DATA_DIR="${SHALEMARO_DATA_DIR:-$HOME/shalemaro-data}"

step() { printf '\n== %s\n' "$1"; }
has() { command -v "$1" >/dev/null 2>&1; }

step "System packages (SSH, tmux, Physical AI Studio prerequisites)"
sudo apt-get update -q
sudo apt-get install -y -q openssh-server tmux git curl ffmpeg libgl1 \
    libglib2.0-0 libusb-1.0-0 libusb-1.0-0-dev libclang-dev pkg-config \
    build-essential g++
sudo systemctl enable --now ssh

step "Never sleep, lock or power down: lid, keys, idle, USB, Wi-Fi"
sudo systemctl mask sleep.target suspend.target hibernate.target \
    hybrid-sleep.target suspend-then-hibernate.target
sudo mkdir -p /etc/systemd/logind.conf.d
sudo tee /etc/systemd/logind.conf.d/no-lid-sleep.conf >/dev/null <<'CONF'
[Login]
HandleLidSwitch=ignore
HandleLidSwitchExternalPower=ignore
HandleLidSwitchDocked=ignore
HandleSuspendKey=ignore
HandleHibernateKey=ignore
IdleAction=ignore
CONF
sudo systemctl kill -s HUP systemd-logind

# Arms and cameras drop out when USB autosuspends them.
sudo tee /etc/udev/rules.d/91-usb-no-autosuspend.rules >/dev/null <<'CONF'
ACTION=="add", SUBSYSTEM=="usb", TEST=="power/control", ATTR{power/control}="on"
CONF
sudo udevadm control --reload
sudo udevadm trigger --subsystem-match=usb --action=add

# Applies at the next Wi-Fi reconnect.
sudo mkdir -p /etc/NetworkManager/conf.d
sudo tee /etc/NetworkManager/conf.d/99-wifi-powersave-off.conf >/dev/null <<'CONF'
[connection]
wifi.powersave = 2
CONF

# Desktop: no automatic suspend, no screen blank, no lock.
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=/run/user/$(id -u)/bus}"
if has gsettings; then
    power="org.gnome.settings-daemon.plugins.power"
    gsettings set "$power" sleep-inactive-ac-type nothing
    gsettings set "$power" sleep-inactive-battery-type nothing
    gsettings set "$power" power-button-action nothing
    gsettings set org.gnome.desktop.session idle-delay 0
    gsettings set org.gnome.desktop.screensaver lock-enabled false
    gsettings set org.gnome.desktop.screensaver idle-activation-enabled false
fi

step "Serial, camera, USB and GPU access for $USER"
for group in dialout video plugdev render; do
    if getent group "$group" >/dev/null; then
        sudo usermod -aG "$group" "$USER"
    fi
done

step "RAPL energy readable without root (for the monitor)"
echo 'ACTION=="add", SUBSYSTEM=="powercap", RUN+="/bin/chmod 0444 /sys%p/energy_uj"' \
    | sudo tee /etc/udev/rules.d/90-rapl-energy.rules >/dev/null
sudo udevadm control --reload
sudo udevadm trigger --subsystem-match=powercap --action=add

step "Tailscale"
if ! has tailscale; then
    curl -fsSL https://tailscale.com/install.sh | sh
fi

step "uv, pixi, Node.js $NODE_MAJOR"
if ! has uv; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
if ! has pixi; then
    curl -fsSL https://pixi.sh/install.sh | bash
fi
export PATH="$HOME/.local/bin:$HOME/.pixi/bin:$PATH"
export NVM_DIR="$HOME/.nvm"
if [ ! -s "$NVM_DIR/nvm.sh" ]; then
    curl -fsSL "https://raw.githubusercontent.com/nvm-sh/nvm/$NVM_VERSION/install.sh" \
        | bash
fi
# shellcheck source=/dev/null
. "$NVM_DIR/nvm.sh"
nvm install "$NODE_MAJOR"

step "Physical AI Studio ($STUDIO_BRANCH) in $STUDIO_DIR"
if [ ! -d "$STUDIO_DIR/.git" ]; then
    git clone --branch "$STUDIO_BRANCH" "$STUDIO_REPO" "$STUDIO_DIR"
else
    # The events, targets and modal patches change tracked files; take them
    # out for the update.
    python3 "$REPO_DIR/scripts/patch_studio_events.py" "$STUDIO_DIR" --revert
    python3 "$REPO_DIR/scripts/patch_studio_modal.py" "$STUDIO_DIR" --revert
    python3 "$REPO_DIR/scripts/patch_studio_targets.py" "$STUDIO_DIR" --revert
    git -C "$STUDIO_DIR" fetch -q origin "$STUDIO_BRANCH"
    git -C "$STUDIO_DIR" checkout -q "$STUDIO_BRANCH"
    git -C "$STUDIO_DIR" pull -q --ff-only
fi
cd "$STUDIO_DIR/application/backend"
[ -f .env ] || cp .env.example .env
# All Studio data in the backed-up data folder (see documentation/setup.md).
mkdir -p "$DATA_DIR/studio"
if ! grep -q "^STORAGE_DIR=" .env; then
    echo "STORAGE_DIR=$DATA_DIR/studio" >>.env
fi
uv sync --extra xpu
cd "$STUDIO_DIR/application/ui"
npm install

# Studio records colour only; this lets its camera publisher send RealSense
# depth for the depth recorder (see documentation/setup.md).
"$STUDIO_DIR/application/backend/.venv/bin/python" \
    "$REPO_DIR/scripts/patch_studio_depth.py"
python3 "$REPO_DIR/scripts/patch_studio_events.py" "$STUDIO_DIR"
# Joint targets and torque release for the HMI's classical skills.
python3 "$REPO_DIR/scripts/patch_studio_targets.py" "$STUDIO_DIR"
# Modal training deploys: the image gets the deploy-time names and secret.
python3 "$REPO_DIR/scripts/patch_studio_modal.py" "$STUDIO_DIR"
# Scalable SmolVLA start noise (stops the arm jitter, see vla-training.md).
"$STUDIO_DIR/application/backend/.venv/bin/python" \
    "$REPO_DIR/scripts/patch_studio_noise.py"

step "Anomalib with OpenVINO and XPU in $ANOMALIB_ENV"
if [ ! -x "$ANOMALIB_ENV/bin/python" ]; then
    uv venv "$ANOMALIB_ENV"
fi
VIRTUAL_ENV="$ANOMALIB_ENV" uv pip install "anomalib[openvino,xpu]"
# YOLO brick finder of the fusion detector (shalemaro.detect.fusion).
VIRTUAL_ENV="$ANOMALIB_ENV" uv pip install "ultralytics==8.4.228"

step "This repo"
if ! grep -q "SHALEMARO_DATA_DIR" "$HOME/.bashrc"; then
    echo "export SHALEMARO_DATA_DIR=\"$DATA_DIR\"" >>"$HOME/.bashrc"
fi
cd "$REPO_DIR/code"
pixi install

step "Hardware check"
echo "Arms (expect two):"
ls /dev/ttyACM* 2>/dev/null || echo "  none found"
echo "Cameras:"
ls /dev/v4l/by-id/ 2>/dev/null || echo "  none found"
"$ANOMALIB_ENV/bin/python" -c \
    "import openvino as ov; print('OpenVINO devices:', ov.Core().available_devices)"

cat <<MSG

== Done. Still to do by hand (documentation/setup.md):
  log out and in again                    # group access
  sudo tailscale up --ssh --advertise-tags=tag:station --hostname=shalemaro
                                          # join the team tailnet as the station
  modal setup (as this user, see the guide) and the Hugging Face token
  cd code && pixi run hf auth login       # HF write token, for the backup
  bash scripts/studio.sh                  # start Studio, monitor, backup
MSG
