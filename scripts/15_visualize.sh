#!/usr/bin/env bash
set -euo pipefail

: "${PROJECT_ROOT:?activate qcs first}"
: "${DATA:?DATA is not set}"
: "${OUT:?OUT is not set}"

cd "$PROJECT_ROOT"
mkdir -p "$OUT/visualizations"

python completion/visualize_completion.py \
  --config configs/completion.yaml \
  --data-root "$DATA" \
  --annotations "$OUT/v1.0-trainval-permanence/completed/sample_annotation.json" \
  --boxes "$OUT/work/completed_boxes.json" \
  --out-dir "$OUT/visualizations" \
  "$@"
