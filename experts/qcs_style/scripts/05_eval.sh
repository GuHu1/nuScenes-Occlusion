#!/usr/bin/env bash
set -euo pipefail

: "${QCS_ROOT:?activate qcs first}"
: "${LOGS:?LOGS is not set}"

mkdir -p "$LOGS" "$QCS_ROOT/outputs/metrics"
cd "$QCS_ROOT"

nohup python src/eval_gaps.py \
  --pred "$QCS_ROOT/outputs/predictions/val_gaps_qcs.json" \
  --gt "$QCS_ROOT/data/val_gaps_map.json" \
  --out-json "$QCS_ROOT/outputs/metrics/val_gaps_qcs_metrics.json" \
  --out-csv "$QCS_ROOT/outputs/metrics/val_gaps_qcs_metrics.csv" \
  > "$LOGS/eval_qcs.log" 2>&1 &

echo $! > "$LOGS/eval_qcs.pid"
echo "started QCStyle evaluation: pid $(cat "$LOGS/eval_qcs.pid"), log $LOGS/eval_qcs.log"
