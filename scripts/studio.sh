#!/usr/bin/env bash
# Starts Physical AI Studio (backend and UI), the system monitor, the data
# backup and the RealSense depth recorder in a tmux session named studio, so
# they keep running after an SSH session ends.
# UI: http://localhost:3000, backend: http://localhost:7860.
# Attach with: tmux attach -t studio. Stop with: tmux kill-session -t studio
set -euo pipefail

STUDIO_DIR="${STUDIO_DIR:-$HOME/physical-ai-studio}"
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
export SHALEMARO_DATA_DIR="${SHALEMARO_DATA_DIR:-$HOME/shalemaro-data}"
export SHALEMARO_HF_REPO="${SHALEMARO_HF_REPO:-shalemaro-erh/shalemaro-data}"
# RealSense cameras whose depth is recorded: inspect camera, overhead cam.
DEPTH_SERIALS="${SHALEMARO_DEPTH_SERIALS:-243622060154 243622060230}"
SESSION="studio"

if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "Already running. Attach with: tmux attach -t $SESSION"
    exit 0
fi

tmux new-session -d -s "$SESSION" -n backend \
    "cd '$STUDIO_DIR/application/backend' && uv run --extra xpu physicalai-studio serve; bash"
tmux new-window -t "$SESSION" -n ui \
    ". '$HOME/.nvm/nvm.sh' && cd '$STUDIO_DIR/application/ui' && npm run start; bash"
tmux new-window -t "$SESSION" -n monitor \
    "cd '$REPO_DIR/code' && SHALEMARO_DATA_DIR='$SHALEMARO_DATA_DIR' \$HOME/.pixi/bin/pixi run monitor; bash"
tmux new-window -t "$SESSION" -n backup \
    "cd '$REPO_DIR/code' && SHALEMARO_DATA_DIR='$SHALEMARO_DATA_DIR' SHALEMARO_HF_REPO='$SHALEMARO_HF_REPO' \$HOME/.pixi/bin/pixi run backup; bash"
tmux new-window -t "$SESSION" -n depth \
    "cd '$REPO_DIR/code' && SHALEMARO_DATA_DIR='$SHALEMARO_DATA_DIR' PYTHONPATH=. '$STUDIO_DIR/application/backend/.venv/bin/python' -m shalemaro.perception.depth_recorder $DEPTH_SERIALS; bash"
tmux new-window -t "$SESSION" -n link \
    "cd '$REPO_DIR/code' && SHALEMARO_DATA_DIR='$SHALEMARO_DATA_DIR' PYTHONPATH=. '$STUDIO_DIR/application/backend/.venv/bin/python' -m shalemaro.perception.depth_link --watch; bash"
echo "Started. UI on http://localhost:3000 (forward port 3000 and 7860 over SSH)"
