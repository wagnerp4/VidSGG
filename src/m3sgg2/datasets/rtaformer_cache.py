"""Offline cache of RTAformer's frozen spatial-stage outputs.

During temporal training and evaluation the backbone and spatial stage are frozen and the frames
get no augmentation, so each frame's last-layer instance and relation query states are fixed.
build_cache() computes them once per frame; CachedClipDataset rebuilds the same clips as
coco_ag.ag_multi (same reference_offsets and edge clamping), so
model.forward_from_states(ins, rel) equals model(images) on that clip without touching an image.

Layout of a cache directory (one split, one spatial checkpoint):
    states.npy   [N, 2, Q, d] float16 (memory-mapped): instance states, relation states
    targets.pt   list of N coco_ag targets, row-aligned with states.npy
    index.json   split, row -> image_id / video_id, per-video frame order, provenance
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

from m3sgg2.datasets.coco_ag.ag_multi import reference_offsets
from m3sgg2.datasets.coco_ag.ag_single import DSGGDataset, make_coco_transforms
from m3sgg2.datasets.coco_ag.coco_video_parser import CocoVID
from m3sgg2.models.one_stage.common.misc import NestedTensor

SPLIT_FILES = {"train": "ag_train_coco_style.json", "test": "ag_test_coco_style.json"}


def _as_list(batch):
    return batch


def build_cache(
    model,
    ag_path,
    split: str,
    out_dir,
    device,
    batch_size: int = 8,
    num_workers: int = 4,
    max_videos: int = 0,
    provenance: dict | None = None,
) -> int:
    """Cache every frame of `split` whose image exists on disk (first `max_videos` videos if > 0)."""
    root, out = Path(ag_path), Path(out_dir)
    ann = root / "annotations" / SPLIT_FILES[split]
    ds = DSGGDataset(str(root), str(ann), transforms=make_coco_transforms("val"), is_train=False)
    vid = CocoVID(str(ann))

    rows, video_ids, seen = [], [], []
    for i, img_id in enumerate(ds.ids):
        info = ds.coco.loadImgs(img_id)[0]
        if info["video_id"] not in seen:
            if max_videos and len(seen) >= max_videos:
                continue
            seen.append(info["video_id"])
        if (root / info["file_name"]).exists():
            rows.append(i)
            video_ids.append(info["video_id"])
    if not rows:
        raise FileNotFoundError(f"no frames of {ann.name} found under {root}")

    out.mkdir(parents=True, exist_ok=True)
    q, d = model.num_queries, model.transformer.d_model
    states = np.lib.format.open_memmap(
        out / "states.npy", mode="w+", dtype=np.float16, shape=(len(rows), 2, q, d)
    )
    targets = []
    loader = DataLoader(
        Subset(ds, rows), batch_size=batch_size, num_workers=num_workers, collate_fn=_as_list
    )
    r = 0
    model.eval()
    for batch in tqdm(loader, desc=f"cache {split}"):
        x = torch.stack([img for img, _ in batch]).to(device)
        ins, rel = model.spatial_states(
            NestedTensor(x, torch.zeros(x.shape[0], *x.shape[2:], dtype=torch.bool, device=device))
        )
        states[r : r + len(batch), 0] = ins.float().cpu().numpy()
        states[r : r + len(batch), 1] = rel.float().cpu().numpy()
        targets += [t for _, t in batch]
        r += len(batch)
    states.flush()
    torch.save(targets, out / "targets.pt")
    index = {
        "split": split,
        "image_ids": [int(ds.ids[i]) for i in rows],
        "video_ids": [int(v) for v in video_ids],
        "videos": {
            str(v): [int(x) for x in vid.get_img_ids_from_vid(v)] for v in sorted(set(video_ids))
        },
        "num_queries": q,
        "d_model": d,
        **(provenance or {}),
    }
    (out / "index.json").write_text(json.dumps(index), encoding="utf-8")
    return len(rows)


class CachedClipDataset(Dataset):
    """Clips [cur, refs...] of cached spatial states, matching coco_ag.ag_multi item for item.

    Returns (ins [F, Q, d], rel [F, Q, d], target) as float32; F = 1 + num_ref_frames.
    """

    def __init__(self, cache_dir, num_ref_frames: int = 4) -> None:
        cache_dir = Path(cache_dir)
        self.index = json.loads((cache_dir / "index.json").read_text(encoding="utf-8"))
        self.states = np.load(cache_dir / "states.npy", mmap_mode="r")
        self.targets = torch.load(cache_dir / "targets.pt", weights_only=False)
        self.row_of = {img_id: r for r, img_id in enumerate(self.index["image_ids"])}
        self.offsets = reference_offsets(num_ref_frames)

    def __len__(self) -> int:
        return len(self.index["image_ids"])

    def clip_rows(self, r: int) -> list[int]:
        img_id = self.index["image_ids"][r]
        frames = self.index["videos"][str(self.index["video_ids"][r])]
        cur = frames.index(img_id) if img_id in frames else 0
        last = len(frames) - 1
        refs = [frames[max(0, min(cur + off, last))] for off in self.offsets]
        return [r] + [self.row_of[ref] for ref in refs]

    def video_split(self, holdout_frac: float, seed: int = 0) -> tuple[list[int], list[int], list[str]]:
        """Rows split by whole videos: (train_rows, holdout_rows, holdout_video_ids).
        Clips never cross videos, so held-out clips see no training frame."""
        vids = sorted(self.index["videos"])
        n_hold = round(holdout_frac * len(vids))
        held = {vids[i] for i in torch.randperm(len(vids), generator=torch.Generator().manual_seed(seed))[:n_hold]}
        is_held = [str(v) in held for v in self.index["video_ids"]]
        return ([r for r, h in enumerate(is_held) if not h], [r for r, h in enumerate(is_held) if h], sorted(held))

    def __getitem__(self, r: int):
        x = torch.from_numpy(np.asarray(self.states[self.clip_rows(r)], dtype=np.float32))
        return x[:, 0], x[:, 1], self.targets[r]


def collate_cached(batch):
    ins, rel, targets = zip(*batch)
    return torch.stack(ins), torch.stack(rel), list(targets)
