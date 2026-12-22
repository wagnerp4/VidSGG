#!/usr/bin/env bash
set -euo pipefail

# Zero-training checkpoint verification harness for RTAformer on Action Genome.
# Target published numbers (ACCV 2026 Table 1, SGDet):
#   ViT-S/14: WC R@20=45.1, mR@20=30.9 | NC R@20=49.7, mR@20=45.0
#   ViT-B/14: WC R@20=50.1, mR@20=35.6 | NC R@20=55.0, mR@20=50.7
#   ViT-L/14: WC R@20=52.9, mR@20=38.3 | NC R@20=57.8, mR@20=53.5

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RTA_DIR="${ROOT_DIR}/third_party/RTAformer"

AG_PATH="${AG_PATH:-/mnt/f/DATA/VIDEO/action_genome}"
BACKBONE="${BACKBONE:-vit_base_patch14_dinov2}"
CKPT="${CKPT:-exps/temporal_ViT-B.pth}"
NUM_REF="${NUM_REF:-4}"
GPU_ID="${GPU_ID:-0}"

if [ ! -d "${RTA_DIR}" ]; then
  echo "Missing ${RTA_DIR}. Run: bash scripts/setup/fetch_baselines.sh"
  exit 1
fi

cd "${RTA_DIR}"
AG_PATH="${AG_PATH}" BACKBONE="${BACKBONE}" CKPT="${CKPT}" NUM_REF="${NUM_REF}" GPU_ID="${GPU_ID}" \
  bash scripts/eval_temporal.sh
