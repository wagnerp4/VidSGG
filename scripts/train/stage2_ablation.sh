#!/usr/bin/env bash
# Stage-2 (temporal) ablation from spatial-state caches, trained from scratch with the upstream
# recipe, then scored with the post-hoc options (family prior correction, attention temperature).
#
# Why from scratch: the released temporal checkpoints were trained on all of Action Genome, so
# fine-tuning them on AG train is in-sample and hides the effect of a training change (AG200 on
# the Mac: post-hoc heads and refiners learned nothing; see the vault Experiment Log, 2026-12-26).
#
#   AG_PATH=/mnt/f/action_genome CKPT=.../temporal_ViT-S.pth CACHE=/mnt/f/cache/rtaformer_vits \
#   RUNS=/mnt/f/runs/stage2 SEEDS="0 1" scripts/train/stage2_ablation.sh [variant ...]
#
# Variants: control, impartail (hidden labels become negatives), ignore (hidden labels are
# left out), llr (large-loss correction of 1% of the predicate negatives). Default: all four.
set -euo pipefail

PY=${PYTHON:-python3}
: "${AG_PATH:?set AG_PATH}" "${CKPT:?set CKPT}" "${CACHE:?set CACHE}" "${RUNS:?set RUNS}"
SEEDS=${SEEDS:-0}
BACKBONE=${BACKBONE:-vit_small_patch14_dinov2}  # diagnose_rtaformer_cache.py builds ViT-S only
EPOCHS=${EPOCHS:-15}; LR_DROP=${LR_DROP:-7}  # upstream recipe; EPOCHS=1 LR_DROP=1 for a smoke test
VARIANTS=("$@")
[[ ${#VARIANTS[@]} -gt 0 ]] || VARIANTS=(control impartail ignore llr)

for split in train test; do
  [[ -f $CACHE/$split/states.npy ]] || $PY scripts/cache/build_rtaformer_cache.py --ag-path "$AG_PATH" \
    --checkpoint "$CKPT" --backbone "$BACKBONE" --split $split --out "$CACHE/$split"
done

flags() {
  case $1 in
    control) ;;
    impartail) echo --impartail ;;
    ignore) echo --impartail --hidden ignore ;;
    llr) echo --llr-rate 0.01 --llr-mode correct ;;
    *) echo "unknown variant $1" >&2; exit 1 ;;
  esac
}

mkdir -p "$RUNS"
for v in "${VARIANTS[@]}"; do
  for s in $SEEDS; do
    name=${v}_s$s
    [[ -f $RUNS/$name.pth ]] || $PY scripts/train/finetune_rtaformer_cache.py --cache "$CACHE/train" \
      --checkpoint "$CKPT" --backbone "$BACKBONE" --out "$RUNS/$name.pth" --seed "$s" $(flags "$v") \
      --reinit-temporal --epochs "$EPOCHS" --lr 1e-4 --batch-size 32 --lr-drop "$LR_DROP" --warmup-ratio 0.03 \
      2>&1 | tee "$RUNS/$name.train.log"
    $PY scripts/eval/diagnose_rtaformer_cache.py --checkpoint "$RUNS/$name.pth" --eval-cache "$CACHE/test" \
      --train-cache "$CACHE/train" --frequency-baseline --family-tau 0.2 0.3 --attn-temp 2.2 \
      --out "$RUNS/$name.diag.jsonl" 2>&1 | grep -v -i warn | tee "$RUNS/$name.diag.log"
  done
done
