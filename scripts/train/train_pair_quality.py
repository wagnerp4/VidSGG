#!/usr/bin/env python3
"""Train a pair-quality head on a frozen RTAformer temporal checkpoint from the spatial cache.

One frozen pass over the train cache stores the final query states and the Hungarian-matching
targets (see m3sgg2.models.one_stage.common.pair_quality); only the small head trains, so the
model's boxes, classes and predicates stay exactly as they were. Videos the checkpoint held out
(finetune_rtaformer_cache.py --holdout-frac) are skipped, so the head can be tuned on them.

Score with scripts/eval/diagnose_rtaformer_cache.py --pair-head <out> --alpha ...
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from m3sgg2.datasets.rtaformer_cache import CachedClipDataset, collate_cached
from m3sgg2.models.one_stage import build_one_stage_model
from m3sgg2.models.one_stage.common.pair_quality import TARGETS, PairQualityHead, quality_targets
from m3sgg2.utils.device import resolve_device


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cache", type=Path, default=Path("~/data/cache/rtaformer_vits/train").expanduser())
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--target", choices=TARGETS, default="iou")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    model, criterion, _ = build_one_stage_model(
        "rtaformer", stage="temporal", backbone="vit_small_patch14_dinov2", pretrained_backbone=False,
        num_queries=100, num_ref_frames=4, device=str(device))
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict({k.removeprefix("module."): v for k, v in ck.get("model", ck).items()})
    model.to(device).eval()

    full = CachedClipDataset(args.cache, num_ref_frames=4)
    held = set(ck.get("holdout_videos", []))
    rows = [r for r, v in enumerate(full.index["video_ids"]) if str(v) not in held]
    ins_h, rel_h, tgt = [], [], []
    with torch.no_grad():
        for ins, rel, targets in DataLoader(Subset(full, rows), batch_size=16, collate_fn=collate_cached):
            targets = [{k: v.to(device) if torch.is_tensor(v) else v for k, v in t.items()} for t in targets]
            out = model.forward_from_states(ins.to(device), rel.to(device), return_hidden=True)
            indices = criterion.matcher({k: v for k, v in out.items() if k.startswith("pred_")}, targets)
            tgt.append(quality_targets(out, targets, indices, args.target).cpu())
            ins_h.append(out["ins_hidden"].half().cpu())
            rel_h.append(out["rel_hidden"].half().cpu())
    ins_h, rel_h, tgt = torch.cat(ins_h), torch.cat(rel_h), torch.cat(tgt)
    print(f"frames={len(tgt)} positives/frame={(tgt > 0).float().sum(1).mean():.2f} target={args.target}")

    head = PairQualityHead(d_model=ins_h.shape[-1]).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(args.seed)
    for epoch in range(args.epochs):
        perm, total = torch.randperm(len(tgt), generator=gen), 0.0
        for i in range(0, len(perm), args.batch_size):
            b = perm[i:i + args.batch_size]
            logits = head(ins_h[b].to(device), rel_h[b].to(device))
            loss = F.binary_cross_entropy_with_logits(logits, tgt[b].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        print(f"epoch {epoch} bce {total / len(tgt):.4f}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"head": head.state_dict(), "target": args.target, "checkpoint": str(args.checkpoint),
                "holdout_videos": sorted(held)}, args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
