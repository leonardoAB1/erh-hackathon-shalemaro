#!/usr/bin/env bash
# Starts the operator HMI on the station with Studio's Python, which has
# fastapi, uvicorn, opencv, openvino and Studio's camera transport.
# Open http://localhost:8000. Ctrl+C sends an emergency stop.
# Extra arguments go to the HMI, for example: scripts/hmi.sh --fake
set -euo pipefail

STUDIO_DIR="${STUDIO_DIR:-$HOME/physical-ai-studio}"
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
export SHALEMARO_DATA_DIR="${SHALEMARO_DATA_DIR:-$HOME/shalemaro-data}"

cd "$REPO_DIR/code"
PYTHONPATH=. exec "$STUDIO_DIR/application/backend/.venv/bin/python" \
    -m shalemaro.hmi "$@"
