#!/usr/bin/env bash
# Starts Physical AI Studio (backend and UI), the system monitor and the data
# backup in a tmux session named studio, so they keep running after an SSH
# session ends.
# UI: http://localhost:3000, backend: http://localhost:7860.
# Attach with: tmux attach -t studio. Stop with: tmux kill-session -t studio
set -euo pipefail

STUDIO_DIR="${STUDIO_DIR:-$HOME/physical-ai-studio}"
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
export SHALEMARO_DATA_DIR="${SHALEMARO_DATA_DIR:-$HOME/shalemaro-data}"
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
    "cd '$REPO_DIR/code' && SHALEMARO_DATA_DIR='$SHALEMARO_DATA_DIR' \$HOME/.pixi/bin/pixi run backup; bash"
echo "Started. UI on http://localhost:3000 (forward port 3000 and 7860 over SSH)"
