#!/usr/bin/env bash
set -euo pipefail

: "${PROJECT_ROOT:?activate qcs first}"
: "${DATA:?DATA is not set}"
: "${OUT:?OUT is not set}"

cd "$PROJECT_ROOT"
BASE="$OUT/v1.0-trainval-permanence"

python completion/validate_dataset.py \
  --data-root "$DATA" \
  --completed "$BASE/completed/sample_annotation.json" \
  --preserved "$BASE/preserved/sample_annotation.json" \
  --instances "$BASE/completed/instance.json" \
  --samples "$BASE/completed/sample.json" \
  --boxes "$OUT/work/completed_boxes.json" \
  --out "$BASE/reports/validation_report.json"
