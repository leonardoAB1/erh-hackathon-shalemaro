#!/usr/bin/env bash
# Sets up a team member's own laptop (Linux or macOS) to work on the station
# laptop over SSH. Run: bash scripts/setup_client.sh <station-host> <station-user>
# where <station-host> is the station's Tailscale name, normally shalemaro.
# Safe to run again.
set -euo pipefail

if [ "$#" -ne 2 ]; then
    echo "Usage: bash scripts/setup_client.sh <station-host> <station-user>"
    exit 1
fi
STATION_HOST="$1"
STATION_USER="$2"
KEY="$HOME/.ssh/id_ed25519"
CONFIG="$HOME/.ssh/config"

step() { printf '\n== %s\n' "$1"; }

step "SSH key"
mkdir -p "$HOME/.ssh" && chmod 700 "$HOME/.ssh"
if [ ! -f "$KEY" ]; then
    ssh-keygen -t ed25519 -f "$KEY" -N "" -C "shalemaro"
fi
echo "Add this key to GitHub (https://github.com/settings/keys) to push from"
echo "the station; the station itself is reached with Tailscale SSH:"
cat "$KEY.pub"

step "SSH config entry: shalemaro"
touch "$CONFIG" && chmod 600 "$CONFIG"
if ! grep -q "^Host shalemaro$" "$CONFIG"; then
    cat >>"$CONFIG" <<CFG

Host shalemaro
    HostName $STATION_HOST
    User $STATION_USER
    ForwardAgent yes
    LocalForward 3000 localhost:3000
    LocalForward 7860 localhost:7860
CFG
fi

step "Tailscale"
if ! command -v tailscale >/dev/null 2>&1; then
    echo "Install Tailscale: https://tailscale.com/download"
    echo "then run: sudo tailscale up (sign in with GitHub, pick shalemaro-erh)"
else
    tailscale status >/dev/null 2>&1 \
        || echo "Run: sudo tailscale up (sign in with GitHub, pick shalemaro-erh)"
fi

step "GitHub key in the agent (for pushes from the station)"
ssh-add -l >/dev/null 2>&1 || echo "Start an agent and add your GitHub key: ssh-add"

cat <<MSG

== Done. Connect with: ssh shalemaro
   Physical AI Studio then opens in your browser at http://localhost:3000
   VS Code: Remote-SSH extension, host shalemaro
MSG
