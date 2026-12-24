#!/usr/bin/env python3
"""Cache RTAformer's frozen spatial-stage query states for one Action Genome split.

    python scripts/cache/build_rtaformer_cache.py --ag-path ~/data/action_genome \\
        --checkpoint ~/data/checkpoints/rtaformer/temporal_ViT-S.pth --split test \\
        --out ~/data/cache/rtaformer_vits/test

Then evaluate or train the temporal stage from it, e.g.
run_rtaformer_eval.py --cache <out> --checkpoint <same checkpoint>.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch

from m3sgg2.datasets.rtaformer_cache import build_cache
from m3sgg2.models.one_stage import build_one_stage_model
from m3sgg2.utils.device import resolve_device


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ag-path", type=Path, required=True)
    p.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="RTAformer temporal checkpoint (holds the spatial stage)",
    )
    p.add_argument("--backbone", default="vit_small_patch14_dinov2")
    p.add_argument("--split", choices=["train", "test"], required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--max-videos",
        type=int,
        default=0,
        help="Only the first N videos (0 = all with frames on disk)",
    )
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    device = resolve_device(args.device)
    model, _, _ = build_one_stage_model(
        "rtaformer",
        stage="temporal",
        backbone=args.backbone,
        pretrained_backbone=False,
        device=str(device),
    )
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(
        {k.removeprefix("module."): v for k, v in ckpt.get("model", ckpt).items()}
    )
    model.to(device)

    sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    n = build_cache(
        model,
        args.ag_path.expanduser(),
        args.split,
        args.out.expanduser(),
        device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_videos=args.max_videos,
        provenance={
            "checkpoint": args.checkpoint.name,
            "checkpoint_sha256": sha,
            "backbone": args.backbone,
        },
    )
    print(f"Cached {n} frames of {args.split} -> {args.out}")


if __name__ == "__main__":
    main()
