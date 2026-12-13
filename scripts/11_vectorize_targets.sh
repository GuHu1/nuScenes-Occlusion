#!/usr/bin/env bash
set -euo pipefail

: "${PROJECT_ROOT:?activate qcs first}"
: "${QCS_ROOT:?QCS_ROOT is not set}"
: "${DATA:?DATA is not set}"
: "${OUT:?OUT is not set}"

cd "$PROJECT_ROOT"

python "$QCS_ROOT/src/data/map_vectorizer.py" \
  --gaps "$OUT/work/completion_targets.json" \
  --data-root "$DATA" \
  --out "$OUT/work/completion_targets_map.json"
