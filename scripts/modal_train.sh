#!/usr/bin/env bash
# Start a Modal training run (detached: survives closing SSH / the laptop).
#   DATASET=<studio dataset id> BASE=<model.ckpt> RUN=smolvla-ft2 EPOCHS=10 bash scripts/modal_train.sh
#   DATASET=<studio dataset id> POLICY=act RUN=act-pick EPOCHS=10 bash scripts/modal_train.sh
# Log: ~/shalemaro-data/logs/modal/<RUN>.log. When done: scripts/modal_finish.sh <RUN>
# See documentation/vla-training.md.
set -euo pipefail
cd "$(dirname "$0")"
PY=~/physical-ai-studio/application/backend/.venv/bin/python
: "${DATASET:?set DATASET=<studio dataset id>}"
RUN="${RUN:-smolvla-ft}"; EPOCHS="${EPOCHS:-8}"; POLICY="${POLICY:-smolvla}"
BATCH="${BATCH:-$([ "$POLICY" = smolvla ] && echo 64 || echo 32)}"
export FT_DATASET=~/shalemaro-data/studio/datasets/$DATASET
[ -n "${BASE:-}" ] && export FT_BASE="$BASE"
python3 -c "import json;i=json.load(open('$FT_DATASET/meta/info.json'));print(i['total_episodes'],'episodes,',i['total_tasks'],'task(s)')"
read -r -p "Train $POLICY $RUN: $EPOCHS epochs, batch $BATCH on ${FT_GPU:-H100}? [y/N] " ok
[[ "$ok" =~ ^[Yy]$ ]] || exit 1
LOG=~/shalemaro-data/logs/modal/$RUN.log; mkdir -p "$(dirname "$LOG")"
setsid nohup "$PY" -m modal run --detach modal_train.py --policy "$POLICY" \
    --run "$RUN" --epochs "$EPOCHS" --batch "$BATCH" > "$LOG" 2>&1 < /dev/null &
echo "started, log: $LOG"
