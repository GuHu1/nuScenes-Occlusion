#!/usr/bin/env bash
set -euo pipefail

: "${PROJECT_ROOT:?activate qcs first}"
: "${DATA:?DATA is not set}"
: "${OUT:?OUT is not set}"

cd "$PROJECT_ROOT"
BASE="$OUT/v1.0-trainval-permanence"

export_full=0
hardlink=0
for arg in "$@"; do
  case "$arg" in
    --full)
      export_full=1
      ;;
    --hardlink)
      hardlink=1
      ;;
    *)
      echo "unknown option: $arg" >&2
      exit 2
      ;;
  esac
done

if [ "$hardlink" -eq 1 ] && [ "$export_full" -eq 0 ]; then
  echo "--hardlink requires --full" >&2
  exit 2
fi

python completion/merge_annotations.py \
  --config configs/completion.yaml \
  --data-root "$DATA" \
  --boxes "$OUT/work/completed_boxes.json" \
  --out-dir "$BASE"

if [ "$export_full" -eq 1 ]; then
  hardlink_args=()
  if [ "$hardlink" -eq 1 ]; then
    hardlink_args=(--hardlink)
  fi
  python completion/export_dataset.py \
    --config configs/completion.yaml \
    --data-root "$DATA" \
    --version v1.0-trainval \
    --annotations "$BASE" \
    --links completed \
    --out "$OUT/dataset/v1.0-trainval-completed" \
    "${hardlink_args[@]}"
  python completion/export_dataset.py \
    --config configs/completion.yaml \
    --data-root "$DATA" \
    --version v1.0-trainval \
    --annotations "$BASE" \
    --links preserved \
    --out "$OUT/dataset/v1.0-trainval-preserved" \
    "${hardlink_args[@]}"
fi
