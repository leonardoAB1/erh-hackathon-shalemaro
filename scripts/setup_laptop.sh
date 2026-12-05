#!/usr/bin/env bash
# One-time setup of the Ubuntu 26.04 station laptop for remote work over SSH.
# Run it at the laptop: bash scripts/setup_laptop.sh
# Safe to run again. Tailscale login stays manual (see
# documentation/laptop-setup.md).
set -euo pipefail

echo "== SSH server and tmux"
sudo apt-get update -q
sudo apt-get install -y -q openssh-server tmux
sudo systemctl enable --now ssh

echo "== No sleep, no suspend on lid close"
sudo systemctl mask sleep.target suspend.target hibernate.target \
    hybrid-sleep.target
sudo mkdir -p /etc/systemd/logind.conf.d
printf '[Login]\nHandleLidSwitch=ignore\nHandleLidSwitchExternalPower=ignore\n' \
    | sudo tee /etc/systemd/logind.conf.d/no-lid-sleep.conf >/dev/null
echo "Lid setting applies after: sudo systemctl restart systemd-logind"

echo "== Serial and camera access for $USER"
sudo usermod -aG dialout,video "$USER"
echo "Group change applies after logging out and in again"

echo "== Hardware check"
echo "Arms (expect two):"
ls /dev/ttyACM* 2>/dev/null || echo "  none found"
echo "Cameras:"
ls /dev/v4l/by-id/ 2>/dev/null || echo "  none found"
if python3 -c "import openvino" 2>/dev/null; then
    python3 -c "import openvino as ov; print('OpenVINO devices:', \
ov.Core().available_devices)"
else
    echo "OpenVINO not importable from system python3; check inside the"
    echo "Physical AI Studio environment"
fi

echo "== Addresses"
hostname -I
