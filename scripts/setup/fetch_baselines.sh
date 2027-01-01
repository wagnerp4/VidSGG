#!/usr/bin/env bash
set -euo pipefail

# Clone upstream SOTA VidSGG reference repositories into third_party/ (gitignored).
# Keeps m3sgg2 clean & license-respecting while making all upstream baselines locally inspectable/runnable.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TP_DIR="${ROOT_DIR}/third_party"
mkdir -p "${TP_DIR}"

clone_or_update() {
  local name="$1"
  local url="$2"
  local dest="${TP_DIR}/${name}"
  if [ -d "${dest}/.git" ]; then
    echo "[skip] ${name} already cloned at ${dest}"
  else
    echo "[clone] ${name} <- ${url}"
    git clone --depth 1 "${url}" "${dest}"
  fi
}

# One-stage SOTA lineage (shared DETR / COCO-AG format)
clone_or_update "RTAformer" "https://github.com/sejong-rcv/RTAformer.git"
clone_or_update "UNO" "https://github.com/Fsoft-AIC/UNO.git"
clone_or_update "OED" "https://github.com/guanw-pku/OED.git"

# Two-stage debiasing SOTA (CVPR 2025 Highlight)
clone_or_update "ImparTail" "https://github.com/rohithpeddi/ImparTail.git"

# Official Action Genome dataset toolkit
clone_or_update "ActionGenome" "https://github.com/JingweiJ/ActionGenome.git"

echo "Done! All public SOTA reference repos are available under ${TP_DIR}."
echo "Note: DiffVSGG (kagawa588/DiffVsgg) has README-only and VOST-SGG is not yet publicly released."
