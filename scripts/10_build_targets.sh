#!/usr/bin/env bash
set -euo pipefail

: "${PROJECT_ROOT:?activate qcs first}"
: "${DATA:?DATA is not set}"
: "${OUT:?OUT is not set}"

cd "$PROJECT_ROOT"
mkdir -p "$OUT/work" "$OUT/logs"

python completion/build_targets.py \
  --config configs/completion.yaml \
  --data-root "$DATA" \
  --out "$OUT/work/completion_targets.json" \
  "$@"
