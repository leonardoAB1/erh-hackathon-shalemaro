#!/usr/bin/env bash
# Scores so far of a running Modal training run.
#   bash scripts/modal_status.sh smolvla-ft2
# Prints epoch, step, val/action_error (lower is better), one row per epoch.
set -uo pipefail
RUN="${1:?run name}"
PY=~/physical-ai-studio/application/backend/.venv/bin/python
CTR=$("$PY" -m modal container list --json | python3 -c \
    "import json,sys;print(next((c['container_id'] for c in json.load(sys.stdin) if c['app_name']=='shalemaro-finetune'),''))")
[ -n "$CTR" ] || { echo "no run going: finished or stopped (see modal app list)"; exit 1; }
for _ in 1 2 3 4 5; do  # modal exec sometimes returns nothing: retry
    out=$("$PY" -m modal container exec --no-pty "$CTR" -- sh -c \
        "grep -v ',,,,,,,,' /tmp/cache/$RUN/version_0/metrics.csv | cut -d, -f1,3,5; tail -1 /tmp/cache/$RUN/version_0/metrics.csv | cut -d, -f3 | sed 's/^/now at step /'")
    [ -n "$out" ] && { echo "$out"; exit 0; }
done
echo "no answer from the container, try again"
