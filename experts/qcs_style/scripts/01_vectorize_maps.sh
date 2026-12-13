#!/usr/bin/env bash
set -euo pipefail

: "${QCS_ROOT:?activate qcs first}"
: "${DATA:?DATA is not set}"

cd "$QCS_ROOT"

python src/data/map_vectorizer.py \
  --gaps "$QCS_ROOT/data/train_gaps.json" \
  --data-root "$DATA" \
  --version v1.0-trainval \
  --out "$QCS_ROOT/data/train_gaps_map.json"

python src/data/map_vectorizer.py \
  --gaps "$QCS_ROOT/data/val_gaps.json" \
  --data-root "$DATA" \
  --version v1.0-trainval \
  --out "$QCS_ROOT/data/val_gaps_map.json"
