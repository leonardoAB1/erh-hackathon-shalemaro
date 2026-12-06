#!/usr/bin/env bash
# Prints the follower's current joints as a [poses.<name>] table for
# code/station.toml, with Studio's Python. It reads only: teleoperate the
# arm to the pose in Studio, close that Studio page, stop the HMI, then
# run, for example: scripts/teach.sh --name home
set -euo pipefail

STUDIO_DIR="${STUDIO_DIR:-$HOME/physical-ai-studio}"
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"

cd "$REPO_DIR/code"
PYTHONPATH=. exec "$STUDIO_DIR/application/backend/.venv/bin/python" \
    -m shalemaro.policy.teach "$@"
