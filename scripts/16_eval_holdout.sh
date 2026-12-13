#!/usr/bin/env bash
set -euo pipefail

: "${PROJECT_ROOT:?activate qcs first}"
: "${DATA:?DATA is not set}"
: "${OUT:?OUT is not set}"

cd "$PROJECT_ROOT"
mkdir -p "$OUT/holdout"

python completion/eval_holdout.py \
  --config configs/completion.yaml \
  --data-root "$DATA" \
  --split val \
  --targets-out "$OUT/holdout/holdout_targets.json" \
  --targets-map "$OUT/holdout/holdout_targets_map.json" \
  --qcs-targets "$OUT/holdout/holdout_qcs_targets.json" \
  --qcs-pred "$OUT/holdout/holdout_qcs_pred.json" \
  --boxes "$OUT/holdout/holdout_boxes.json" \
  --out "$OUT/holdout/holdout_report.json" \
  --csv "$OUT/holdout/holdout_report.csv" \
  --qcs-ckpt "${QCS_CKPT:-$PROJECT_ROOT/experts/qcs_style/outputs/checkpoints/qcs_multiclass_final/best.pt}" \
  --laformer-ckpt "${LAFORMER_CKPT:-$PROJECT_ROOT/experts/laformer/outputs/best.pt}" \
  --device "${QCS_DEVICE:-cuda:0}" \
  --batch-size "${QCS_BATCH_SIZE:-128}" \
  "$@"
