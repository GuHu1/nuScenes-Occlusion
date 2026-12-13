#!/usr/bin/env bash
set -euo pipefail

: "${PROJECT_ROOT:?activate qcs first}"
: "${OUT:?OUT is not set}"

cd "$PROJECT_ROOT"
mkdir -p "$OUT/work" "$OUT/logs"

python completion/run_experts.py \
  --config configs/completion.yaml \
  --targets "$OUT/work/completion_targets_map.json" \
  --qcs-ckpt "${QCS_CKPT:-$PROJECT_ROOT/experts/qcs_style/outputs/checkpoints/qcs_multiclass_final/best.pt}" \
  --laformer-ckpt "${LAFORMER_CKPT:-$PROJECT_ROOT/experts/laformer/outputs/best.pt}" \
  --out "$OUT/work/completed_boxes.json" \
  --batch-size "${QCS_BATCH_SIZE:-128}" \
  --device "${QCS_DEVICE:-cuda:0}"
