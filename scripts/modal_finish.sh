#!/usr/bin/env bash
# After a Modal run: download it, apply the SmolVLA noise fix, import into Studio.
#   DS_ID=<dataset id> BASE_ID=<parent model id> VER=<n> bash scripts/modal_finish.sh <run>
# See documentation/vla-training.md.
set -euo pipefail
RUN="${1:?run name}"
HERE="$(cd "$(dirname "$0")" && pwd)"
B=~/physical-ai-studio/application/backend
DEST=~/shalemaro-data/modal-models
DS_ID="${DS_ID:-a2d6cc58-02c9-406b-b981-ed2e06cb9dc1}"
BASE_ID="${BASE_ID:-906b5f98-981c-4f7b-b561-fa62b4341f9b}"
VER="${VER:-2}"
mkdir -p "$DEST"; rm -rf "${DEST:?}/$RUN"
"$B/.venv/bin/python" -m modal volume get shalemaro-ft "outputs/$RUN" "$DEST/"
LINEAGE=""
case "$RUN" in smolvla*)
    "$B/.venv/bin/python" "$HERE/patch_studio_noise.py" "$DEST/$RUN"
    LINEAGE="--base-model-id $BASE_ID --version $VER";;
esac
cd "$B" && .venv/bin/physicalai-studio models import-dir --source-dir "$DEST/$RUN" \
    --project-id dd36f70d-5e0e-4b7a-8b61-e088cbd4d7b7 --dataset-id "$DS_ID" \
    --model-name "$RUN" $LINEAGE
echo "Imported. In Studio: Models -> $RUN -> Run model -> OpenVINO -> GPU"
