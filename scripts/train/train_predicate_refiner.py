#!/usr/bin/env python3
"""Train a residual predicate refiner on a frozen RTAformer temporal checkpoint from the cache.

One frozen pass over the train cache stores the head outputs, the final query states and the
Hungarian matching; the refiner (m3sgg2.models.one_stage.common.predicate_refiner) then trains
with the model's own predicate losses on the matched queries. Videos the checkpoint held out are
skipped. --depth adds per-query depth cues from scripts/data/cache_depth.py maps of the cache.

Score with scripts/eval/diagnose_rtaformer_cache.py --refiner <out>.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from m3sgg2.datasets.rtaformer_cache import CachedClipDataset, collate_cached
from m3sgg2.models.one_stage import build_one_stage_model
from m3sgg2.models.one_stage.common.predicate_refiner import PredicateRefiner, box_depth_features
from m3sgg2.utils.device import resolve_device

KEEP = ("pred_obj_logits", "pred_sub_boxes", "pred_obj_boxes", "pred_attn_logits", "pred_spatial_logits",
        "pred_contacting_logits", "ins_hidden", "rel_hidden")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cache", type=Path, default=Path("~/data/cache/rtaformer_vits/train").expanduser())
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--depth", type=Path, help="depth.npy of the train cache (scripts/data/cache_depth.py)")
    p.add_argument("--fold", type=int, choices=[0, 1],
                   help="train on one half of the cache's videos (video_split(0.5)), keep the other for scoring")
    p.add_argument("--no-states", action="store_true", help="geometry (+ extra) only, no query states")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--batch-size", type=int, default=16)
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
    criterion.to(device).train()

    full = CachedClipDataset(args.cache, num_ref_frames=4)
    held = set(ck.get("holdout_videos", []))
    rows = [r for r, v in enumerate(full.index["video_ids"]) if str(v) not in held]
    eval_videos = []
    if args.fold is not None:  # 2-fold cross-fitting by video, e.g. on the test cache
        first, second, first_videos = full.video_split(0.5)
        rows = first if args.fold == 0 else second
        eval_videos = first_videos if args.fold == 0 else sorted(set(full.index["videos"]) - set(first_videos))
    store, indices, targets_all = {k: [] for k in KEEP}, [], []
    with torch.no_grad():
        for ins, rel, targets in DataLoader(Subset(full, rows), batch_size=16, collate_fn=collate_cached):
            targets = [{k: v.to(device) if torch.is_tensor(v) else v for k, v in t.items()} for t in targets]
            out = model.forward_from_states(ins.to(device), rel.to(device), return_hidden=True)
            indices += [(i.cpu(), j.cpu()) for i, j in criterion.matcher({k: out[k] for k in KEEP[:6]}, targets)]
            for k in KEEP:
                store[k].append(out[k].half().cpu() if k.endswith("hidden") else out[k].float().cpu())
            targets_all += [{k: v for k, v in t.items() if k.endswith("_labels")} for t in targets]
    store = {k: torch.cat(v) for k, v in store.items()}
    n = len(targets_all)
    extra = None
    if args.depth:
        depth = torch.from_numpy(np.load(args.depth)[rows]).float()
        extra = torch.cat([box_depth_features(depth[i:i + 256], store["pred_sub_boxes"][i:i + 256],
                                              store["pred_obj_boxes"][i:i + 256]) for i in range(0, n, 256)])

    refiner = PredicateRefiner(d_model=store["ins_hidden"].shape[-1], use_states=not args.no_states,
                               num_extra=0 if extra is None else extra.shape[-1]).to(device)
    opt = torch.optim.AdamW(refiner.parameters(), lr=args.lr, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(args.seed)
    for epoch in range(args.epochs):
        perm, sums = torch.randperm(n, generator=gen), {}
        for i in range(0, n, args.batch_size):
            b = perm[i:i + args.batch_size].tolist()
            outputs = {k: store[k][b].to(device) for k in KEEP}
            refined = refiner(outputs, None if extra is None else extra[b].to(device))
            losses = criterion.loss_relation_labels(refined, [targets_all[j] for j in b],
                                                    [indices[j] for j in b], 1.0)
            loss = sum(losses.values())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            for k, v in losses.items():
                sums[k] = sums.get(k, 0.0) + v.item() * len(b) / n
        print(f"epoch {epoch} " + " ".join(f"{k} {v:.4f}" for k, v in sums.items()), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"refiner": refiner.state_dict(), "use_states": not args.no_states,
                "num_extra": refiner.num_extra, "checkpoint": str(args.checkpoint),
                "holdout_videos": sorted(held), "eval_videos": eval_videos}, args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
