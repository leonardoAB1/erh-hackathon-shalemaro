#!/usr/bin/env bash
# Starts the operator HMI on the station with Studio's Python, which has
# fastapi, uvicorn, opencv, openvino and Studio's camera transport.
# Open http://localhost:8000. Ctrl+C sends an emergency stop.
# Extra arguments go to the HMI, for example: scripts/hmi.sh --fake
set -euo pipefail

STUDIO_DIR="${STUDIO_DIR:-$HOME/physical-ai-studio}"
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
export SHALEMARO_DATA_DIR="${SHALEMARO_DATA_DIR:-$HOME/shalemaro-data}"

# Without Studio's targets patch, taught and IK moves are ignored and fail
# as "stall" (6 Dec). A Studio update or another patch can drop it.
if [[ " $* " != *" --fake "* ]] &&
    [ ! -f "$STUDIO_DIR/application/backend/src/runtime_session/controls/targets.py" ]; then
    echo "Studio lacks the targets patch: run" >&2
    echo "  python3 $REPO_DIR/scripts/patch_studio_targets.py $STUDIO_DIR" >&2
    echo "then restart Studio's backend and this HMI." >&2
    exit 1
fi

cd "$REPO_DIR/code"
PYTHONPATH=. exec "$STUDIO_DIR/application/backend/.venv/bin/python" \
    -m shalemaro.hmi "$@"
