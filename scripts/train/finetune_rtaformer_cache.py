#!/usr/bin/env python3
"""Fine-tune the RTAformer temporal stage from a spatial-state cache, optionally with ImparTail.

Same rules as upstream train_one_epoch_temporal: only parameters with 'temporal' in the
name train, the frozen spatial modules stay in eval mode, AdamW with weight decay 1e-4,
gradient clipping at 0.1 and linear warmup. --impartail masks the predicate losses with
the upstream curriculum: 40% partial annotations in epoch 0, 10% after.

--reinit-temporal trains stage 2 from scratch the way upstream main.py --stage temporal starts
from a spatial checkpoint: the temporal heads are copies of the trained spatial heads and every
other temporal module is freshly initialised (upstream recipe: --epochs 15 --lr 1e-4
--batch-size 32 --lr-drop 7 --warmup-ratio 0.03). Use it whenever the base checkpoint's
temporal stage has already seen the training videos.

Evaluate the result with scripts/eval/run_rtaformer_eval.py --cache <test cache>.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from m3sgg2.datasets.rtaformer_cache import CachedClipDataset, collate_cached
from m3sgg2.models.one_stage import build_one_stage_model
from m3sgg2.models.one_stage.common.impartail import PartialAnnotationSampler, curriculum_ratio
from m3sgg2.utils.device import resolve_device


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cache", type=Path, required=True, help="train-split cache directory")
    p.add_argument("--checkpoint", type=Path, required=True, help="temporal-stage checkpoint to start from")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--backbone", default="vit_small_patch14_dinov2")
    p.add_argument("--impartail", action="store_true")
    p.add_argument("--hidden", choices=["negative", "ignore"], default="negative",
                   help="ImparTail: a hidden positive becomes a negative (upstream) or is left out of the loss")
    p.add_argument("--llr-rate", type=float, default=0.0,
                   help="large-loss rejection: share of predicate negatives with the largest loss per batch")
    p.add_argument("--llr-mode", choices=["reject", "correct"], default="reject")
    p.add_argument("--reinit-temporal", action="store_true",
                   help="train stage 2 from scratch: temporal heads copied from the spatial heads")
    p.add_argument("--lr-drop", type=int, nargs="*", default=[], help="epochs at which lr drops x0.1")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--clip-max-norm", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--holdout-frac", type=float, default=0.0,
                   help="hold out this fraction of videos (split seed 0) for tuning, e.g. a prior-correction tau")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    model, criterion, _ = build_one_stage_model(
        "rtaformer", stage="temporal", backbone=args.backbone, pretrained_backbone=False,
        enc_layers=6, dec_layers_hopd=6, dec_layers_interaction=6, num_queries=100,
        num_ref_frames=4, device=str(device))
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = {k.removeprefix("module."): v for k, v in ckpt.get("model", ckpt).items()}
    if args.reinit_temporal:
        fresh = model.state_dict()
        for k in state:
            head = k.split(".")[0]
            if head.startswith("temporal_") and ("class_embed" in head or "bbox_embed" in head):
                state[k] = state[k.removeprefix("temporal_")].clone()
            elif "temporal" in k:
                state[k] = fresh[k].clone()
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    for name, param in model.named_parameters():
        param.requires_grad = "temporal" in name
    model.to(device)
    criterion.to(device)
    criterion.llr_rate, criterion.llr_mode = args.llr_rate, args.llr_mode

    full = CachedClipDataset(args.cache, num_ref_frames=4)
    train_rows, _, holdout_videos = full.video_split(args.holdout_frac)
    dataset = Subset(full, train_rows)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_cached,
                        generator=torch.Generator().manual_seed(args.seed))
    train_targets = [full.targets[r] for r in train_rows]
    sampler = PartialAnnotationSampler.from_targets(train_targets, args.hidden) if args.impartail else None
    mask_rng = torch.Generator().manual_seed(args.seed + 1)

    trainable = [q for q in model.parameters() if q.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    total = args.epochs * len(loader)
    warmup = int(args.warmup_ratio * total)
    drops = [d * len(loader) for d in args.lr_drop]
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda u: min(1.0, (u + 1) / max(1, warmup)) * 0.1 ** sum(u >= d for d in drops))
    weights = criterion.weight_dict
    print(f"device={device} frames={len(dataset)} steps={total} trainable={sum(q.numel() for q in trainable)}"
          f" impartail={args.impartail} hidden={args.hidden} llr={args.llr_rate}/{args.llr_mode}")

    history = []
    for epoch in range(args.epochs):
        model.train()
        criterion.train()
        model.set_frozen_spatial_eval()
        ratio = curriculum_ratio(epoch)
        sums, steps, t0 = {}, 0, time.time()
        for ins, rel, targets in tqdm(loader, desc=f"epoch {epoch}"):
            if sampler is not None:
                targets = [sampler.sample(t, ratio, mask_rng) for t in targets]
            targets = [{k: v.to(device) if torch.is_tensor(v) else v for k, v in t.items()} for t in targets]
            outputs = model.forward_from_states(ins.to(device), rel.to(device))
            loss_dict = criterion(outputs, targets)
            loss = sum(loss_dict[k] * weights[k] for k in loss_dict if k in weights)
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"non-finite loss: { {k: v.item() for k, v in loss_dict.items()} }")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, args.clip_max_norm)
            optimizer.step()
            scheduler.step()
            for k in [*weights, "total"]:
                v = loss if k == "total" else loss_dict.get(k)
                if v is not None:
                    sums[k] = sums.get(k, 0.0) + v.item()
            steps += 1
        means = {k: round(v / steps, 4) for k, v in sums.items()}
        history.append({"epoch": epoch, "ratio": ratio if sampler else None,
                        "seconds": round(time.time() - t0, 1), **means})
        print(json.dumps(history[-1]))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "history": history, "holdout_videos": holdout_videos,
                "args": {k: str(v) for k, v in vars(args).items()}}, args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
