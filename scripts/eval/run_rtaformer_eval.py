#!/usr/bin/env python3
"""Evaluate RTAformer (or OED) directly via m3sgg2 on Action Genome (full or subset).

Automatically picks bfloat16 on Ampere+ GPUs (RTX 3090/4090) and float16 on
older GPUs (e.g. GTX 1060), supports --max-videos for fast local smoke checks,
and prints both With Constraint and No Constraint R@K & mR@K.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from m3sgg2.datasets.coco_ag.ag_multi import build as build_ag_multi
from m3sgg2.datasets.coco_ag.ag_single import build as build_ag_single
from m3sgg2.datasets.rtaformer_cache import CachedClipDataset, collate_cached
from m3sgg2.models.one_stage import build_one_stage_model
from m3sgg2.models.one_stage.common.misc import collate_fn as collate_single
from m3sgg2.models.one_stage.common.misc_multi import collate_fn as collate_multi
from m3sgg2.models.one_stage.rtaformer.evaluate_recall import BasicSceneGraphEvaluator
from m3sgg2.utils.device import resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RTAformer on Action Genome via m3sgg2")
    parser.add_argument("--ag-path", type=Path, default=Path("/home/philipp/data/action_genome"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--stage", choices=["spatial", "temporal"], default="temporal")
    parser.add_argument("--backbone", default="vit_small_patch14_dinov2")
    parser.add_argument("--num-ref-frames", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-videos", type=int, default=0, help="Limit evaluation to first N test videos (0 = full test set)")
    parser.add_argument("--only-existing-frames", action="store_true", help="Filter test set to frames currently extracted on disk")
    parser.add_argument("--use-nms-filter", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--cache", type=Path, default=None,
                        help="Evaluate from a spatial-output cache (scripts/cache/build_rtaformer_cache.py) instead of images")
    args = parser.parse_args()

    device = resolve_device(args.device)
    print(f"Device: {device} | Stage: {args.stage} | Backbone: {args.backbone}")
    print(f"Checkpoint: {args.checkpoint}")

    # Build model cleanly via m3sgg2 factory (pretrained_backbone=False since ckpt carries DINOv2 weights!)
    model, _, postprocessors = build_one_stage_model(
        "rtaformer",
        stage=args.stage,
        backbone=args.backbone,
        pretrained_backbone=False,
        enc_layers=6,
        dec_layers_hopd=6,
        dec_layers_interaction=6,
        num_queries=100,
        num_ref_frames=args.num_ref_frames,
        use_nms_filter=args.use_nms_filter,
        device=str(device),
    )

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = ckpt["model"] if "model" in ckpt else ckpt
    state = {k.removeprefix("module."): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"Loaded checkpoint: {len(state)} keys | missing={len(missing)} | unexpected={len(unexpected)}")
    if missing or unexpected:
        print("  WARNING: missing[:5]=", missing[:5], "unexpected[:5]=", unexpected[:5])

    model.to(device)
    model.eval()

    ds_args = SimpleNamespace(
        ag_path=str(args.ag_path),
        num_ref_frames=args.num_ref_frames,
        backbone=args.backbone,
        eval=True,
    )
    if args.cache:
        if args.stage != "temporal":
            raise ValueError("--cache needs --stage temporal")
        dataset, collate_fn = CachedClipDataset(args.cache, args.num_ref_frames), collate_cached
    else:
        dataset = build_ag_multi("val", ds_args) if args.stage == "temporal" else build_ag_single("val", ds_args)
        collate_fn = collate_multi if args.stage == "temporal" else collate_single

    indices = list(range(len(dataset)))
    if not args.cache and (args.only_existing_frames or args.max_videos > 0):
        frames_root = args.ag_path / "frames"
        selected = []
        seen_vids = set()
        for idx, img_id in enumerate(dataset.ids):
            info = dataset.coco.loadImgs(img_id)[0]
            rel = info["file_name"].removeprefix("frames/")
            vid = rel.split("/")[0]
            if args.only_existing_frames and not (frames_root / rel).exists():
                continue
            if args.max_videos > 0 and vid not in seen_vids and len(seen_vids) >= args.max_videos:
                continue
            seen_vids.add(vid)
            selected.append(idx)
        indices = selected
        print(f"Filtered test set: {len(indices)} frames across {len(seen_vids)} videos")

    if not indices:
        raise RuntimeError("No valid test frames found on disk!")

    sub_ds = Subset(dataset, indices) if len(indices) < len(dataset) else dataset
    loader = DataLoader(
        sub_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
    )

    eval_wc = BasicSceneGraphEvaluator(constraint="with", iou_threshold=0.5, nms_filter=args.use_nms_filter)
    eval_nc = BasicSceneGraphEvaluator(constraint="no", iou_threshold=0.5, nms_filter=args.use_nms_filter)

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"Running eval over {len(sub_ds)} frames (amp={use_amp}, dtype={amp_dtype})...")

    t0 = time.time()
    with torch.no_grad():
        for batch in tqdm(loader, desc="Eval RTAformer"):
            if args.cache:
                ins, rel, targets = batch
                outputs = model.forward_from_states(ins.to(device), rel.to(device))
            else:
                samples, targets = batch
                samples = samples.to(device)
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        outputs = model(samples)
                else:
                    outputs = model(samples)

            for k, v in outputs.items():
                if isinstance(v, torch.Tensor) and v.dtype in (torch.float16, torch.bfloat16):
                    outputs[k] = v.float()

            orig_sizes = torch.stack([t["orig_size"] for t in targets], dim=0).to(device)
            results = postprocessors["dsgg"](outputs, orig_sizes)
            eval_wc.evaluate_scene_graph(targets, results)
            eval_nc.evaluate_scene_graph(targets, results)

    elapsed = time.time() - t0
    fps = len(sub_ds) / max(elapsed, 1e-6)
    print(f"\nDone in {elapsed:.1f}s ({fps:.2f} FPS)")
    print("------------------------- WITH CONSTRAINT -------------------------------")
    wc_stats = eval_wc.print_stats()
    print("------------------------- NO CONSTRAINT ---------------------------------")
    nc_stats = eval_nc.print_stats()

    summary = {
        "checkpoint": str(args.checkpoint),
        "backbone": args.backbone,
        "stage": args.stage,
        "num_frames": len(sub_ds),
        "elapsed_s": round(elapsed, 2),
        "fps": round(fps, 2),
        "with_constraint": {k: float(v) for k, v in wc_stats.items()},
        "no_constraint": {k: float(v) for k, v in nc_stats.items()},
    }
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved JSON summary to {args.out_json}")


if __name__ == "__main__":
    main()
