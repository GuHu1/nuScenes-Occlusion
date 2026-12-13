#!/usr/bin/env bash
set -euo pipefail

: "${QCS_ROOT:?activate qcs first}"
: "${LOGS:?LOGS is not set}"

mkdir -p "$LOGS" "$QCS_ROOT/outputs/checkpoints"
cd "$QCS_ROOT"

export CUDA_VISIBLE_DEVICES="${TRAIN_CUDA_VISIBLE_DEVICES:-0,1,2,3}"

nohup python -m torch.distributed.launch --nproc_per_node=4 src/train.py \
  --config configs/qcs_style.yaml \
  --train-gaps "$QCS_ROOT/data/train_gaps_map.json" \
  --val-gaps "$QCS_ROOT/data/val_gaps_map.json" \
  --out-dir "$QCS_ROOT/outputs/checkpoints/qcs_multiclass_final" \
  > "$LOGS/train_qcs_multiclass.log" 2>&1 &

echo $! > "$LOGS/train_qcs_multiclass.pid"
echo "started QCStyle 4-GPU multi-class training: pid $(cat "$LOGS/train_qcs_multiclass.pid"), log $LOGS/train_qcs_multiclass.log"
