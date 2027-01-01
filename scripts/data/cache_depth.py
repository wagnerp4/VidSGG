#!/usr/bin/env python3
"""Cache a small monocular depth map per frame of an RTAformer spatial-state cache.

Runs Depth Anything V2 (Hugging Face transformers) on each cache row's current frame and stores
relative disparity (larger = closer), resized to --size and divided by the frame's 95th
percentile, as float16 [N, H, W] in <cache>/depth.npy, aligned with the cache rows.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from m3sgg2.datasets.rtaformer_cache import CachedClipDataset
from m3sgg2.utils.device import resolve_device


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--frames-root", type=Path, default=Path("~/data/action_genome").expanduser())
    p.add_argument("--model", default="depth-anything/Depth-Anything-V2-Small-hf")
    p.add_argument("--size", type=int, nargs=2, default=[54, 96], help="stored H W")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    device = resolve_device(args.device)
    proc = AutoImageProcessor.from_pretrained(args.model)
    model = AutoModelForDepthEstimation.from_pretrained(args.model).to(device).eval()
    paths = [args.frames_root / t["img_path"] for t in CachedClipDataset(args.cache, num_ref_frames=4).targets]
    out = np.zeros((len(paths), *args.size), dtype=np.float16)
    with torch.no_grad():
        for i in tqdm(range(0, len(paths), args.batch_size), desc="depth"):
            ims = [Image.open(q).convert("RGB") for q in paths[i:i + args.batch_size]]
            # one fixed input size (multiples of 14) so frames of any aspect batch together; boxes
            # are normalised, so the stretched map still lines up with them
            px = proc(images=ims, return_tensors="pt", size={"height": 308, "width": 518},
                      keep_aspect_ratio=False)["pixel_values"].to(device)
            d = model(pixel_values=px).predicted_depth[:, None].float()
            d = F.interpolate(d, size=tuple(args.size), mode="bilinear", align_corners=False)[:, 0]
            d = d / d.flatten(1).quantile(0.95, dim=1).clamp(min=1e-6)[:, None, None]
            out[i:i + len(ims)] = d.cpu().numpy().astype(np.float16)
    np.save(args.cache / "depth.npy", out)
    print(f"saved {args.cache / 'depth.npy'} {out.shape}")


if __name__ == "__main__":
    main()
