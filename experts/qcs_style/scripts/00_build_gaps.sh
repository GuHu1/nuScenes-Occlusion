#!/usr/bin/env bash
set -euo pipefail

: "${QCS_ROOT:?activate qcs first}"
: "${DATA:?DATA is not set}"

CLASSES=(car truck bus trailer construction_vehicle pedestrian motorcycle bicycle)

mkdir -p "$QCS_ROOT/data" "$QCS_ROOT/outputs"
cd "$QCS_ROOT"

python src/data/build_gap_dataset.py \
  --data-root "$DATA" \
  --version v1.0-trainval \
  --split train \
  --classes "${CLASSES[@]}" \
  --history-frames 5 \
  --future-frames 5 \
  --min-gap-frames 4 \
  --max-gap-frames 12 \
  --max-gaps-per-instance 4 \
  --min-gap-distance 3.0 \
  --max-ego-distance 50.0 \
  --out "$QCS_ROOT/data/train_gaps.json"

python src/data/build_gap_dataset.py \
  --data-root "$DATA" \
  --version v1.0-trainval \
  --split val \
  --classes "${CLASSES[@]}" \
  --history-frames 5 \
  --future-frames 5 \
  --min-gap-frames 4 \
  --max-gap-frames 12 \
  --max-gaps-per-instance 4 \
  --min-gap-distance 3.0 \
  --max-ego-distance 50.0 \
  --out "$QCS_ROOT/data/val_gaps.json"
