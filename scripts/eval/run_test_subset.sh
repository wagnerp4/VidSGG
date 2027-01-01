#!/usr/bin/env bash
set -euo pipefail

# Evaluate the released RTAformer checkpoints on the first N Action Genome test videos
# (annotation order of ag_test_coco_style.json). The full test split (1,750 videos, 56,880 frames)
# takes about 15 h per checkpoint on a GTX 1060, so this script is a subset protocol.
#
# Usage:
#   bash scripts/eval/run_test_subset.sh                # N=200 videos, all three checkpoints
#   N=50 bash scripts/eval/run_test_subset.sh           # smaller run
#   AG_PATH=/path/to/action_genome CKPT_DIR=/path/to/rtaformer bash scripts/eval/run_test_subset.sh

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${PY:-${ROOT_DIR}/.venv/bin/python}"
AG_PATH="${AG_PATH:-/home/philipp/data/action_genome}"
CKPT_DIR="${CKPT_DIR:-/mnt/f/DATA/VIDEO/checkpoints/rtaformer}"
N="${N:-200}"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/results/rtaformer}"
mkdir -p "${OUT_DIR}"

run_one() {
  local name="$1" stage="$2" backbone="$3" ckpt="$4"
  local extra=()
  if [ "${stage}" = "temporal" ]; then extra+=(--batch-size 2); fi
  echo "== ${name}"
  PYTHONPATH="${ROOT_DIR}/src" "${PY}" -u "${ROOT_DIR}/scripts/eval/run_rtaformer_eval.py" \
    --ag-path "${AG_PATH}" \
    --checkpoint "${CKPT_DIR}/${ckpt}" \
    --stage "${stage}" \
    --backbone "${backbone}" \
    --device cuda \
    --max-videos "${N}" \
    --num-workers 4 \
    "${extra[@]}" \
    --out-json "${OUT_DIR}/${name}_test${N}.json" \
    2>&1 | tr '\r' '\n' | grep -vE "it/s\]|s/it\]" | tee "${OUT_DIR}/${name}_test${N}.log"
}

# spatial_base.pth is not evaluated here: it stores no backbone weights (only the 256-d transformer
# and heads), and this script builds with pretrained_backbone=False, so the backbone would be random.
run_one "rtaformer_temporal_vits" temporal vit_small_patch14_dinov2 temporal_ViT-S.pth
run_one "rtaformer_temporal_vitb" temporal vit_base_patch14_dinov2 temporal_ViT-B.pth
