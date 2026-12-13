#!/usr/bin/env bash
set -euo pipefail

: "${QCS_ROOT:?activate qcs first}"
: "${LOGS:?LOGS is not set}"

mkdir -p "$LOGS" "$QCS_ROOT/outputs/predictions"
cd "$QCS_ROOT"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

nohup python src/infer.py \
  --ckpt "$QCS_ROOT/outputs/checkpoints/qcs_multiclass_final/best.pt" \
  --gaps "$QCS_ROOT/data/val_gaps_map.json" \
  --device cuda:0 \
  --batch-size 128 \
  --out "$QCS_ROOT/outputs/predictions/val_gaps_qcs.json" \
  > "$LOGS/infer_qcs.log" 2>&1 &

echo $! > "$LOGS/infer_qcs.pid"
echo "started QCStyle inference: pid $(cat "$LOGS/infer_qcs.pid"), log $LOGS/infer_qcs.log"
