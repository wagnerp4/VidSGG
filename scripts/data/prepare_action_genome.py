#!/usr/bin/env python3
"""Verify Action Genome dataset layout and optionally build an AG200 smoke subset.

Expected layout (works for BOTH two-stage .pkl models and one-stage OED/UNO/RTAformer COCO JSONs):
    <data_root>/
    ├── videos/                                     # Charades 480p .mp4 files
    ├── frames/                                     # Sampled frames (<video_id>.mp4/<frame>.png)
    └── annotations/
        ├── frame_list.txt
        ├── object_classes.txt
        ├── relationship_classes.txt
        ├── person_bbox.pkl
        ├── object_bbox_and_relationship.pkl
        ├── object_bbox_and_relationship_filtersmall.pkl
        ├── ag_train_coco_style.json                # From OED Google Drive
        └── ag_test_coco_style.json                 # From OED Google Drive
"""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
from pathlib import Path

REQUIRED_PKL = [
    "frame_list.txt",
    "object_classes.txt",
    "relationship_classes.txt",
    "person_bbox.pkl",
    "object_bbox_and_relationship.pkl",
]

OPTIONAL_TWO_STAGE = [
    "object_bbox_and_relationship_filtersmall.pkl",
]

REQUIRED_COCO = [
    "ag_train_coco_style.json",
    "ag_test_coco_style.json",
]

# Small class lists packed next to the COCO JSONs when they exist (the .pkl files are left out)
PACK_EXTRAS = ["frame_list.txt", "object_classes.txt", "relationship_classes.txt"]


def check_dataset(root: Path) -> int:
    print(f"Checking Action Genome at: {root}")
    if not root.exists():
        print(f"  [MISSING] Root directory does not exist: {root}")
        print("\nDownload checklist:")
        print("  1. Charades 480p videos (~13 GB): https://prior.allenai.org/projects/charades")
        print("     -> extract into <data_root>/videos/")
        print("  2. Action Genome annotations: https://github.com/JingweiJ/ActionGenome")
        print("     -> place into <data_root>/annotations/")
        print("  3. OED/RTAformer COCO JSONs: https://github.com/guanw-pku/OED (Data preparation link)")
        print("     -> place ag_train_coco_style.json & ag_test_coco_style.json into <data_root>/annotations/")
        print("  4. Extract sampled frames in parallel:")
        print(f"     python scripts/data/dump_ag_frames.py --data-root {root} --workers 8")
        return 1

    ann_dir = root / "annotations"
    vid_dir = root / "videos"
    frm_dir = root / "frames"

    n_videos = len(list(vid_dir.glob("*.mp4"))) if vid_dir.exists() else 0
    n_frame_dirs = sum(1 for p in frm_dir.iterdir() if p.is_dir()) if frm_dir.exists() else 0
    print(f"  videos/ : {n_videos} .mp4 files")
    print(f"  frames/ : {n_frame_dirs} video frame directories")

    missing = []
    for name in REQUIRED_PKL + OPTIONAL_TWO_STAGE + REQUIRED_COCO:
        p = ann_dir / name
        tag = "OK" if p.exists() else "MISSING"
        print(f"  [{tag:7}] annotations/{name}")
        if not p.exists() and name in REQUIRED_PKL + REQUIRED_COCO:
            missing.append(name)

    if missing or n_frame_dirs == 0:
        print(f"\nStatus: INCOMPLETE ({len(missing)} missing required annotation files, {n_frame_dirs} frame dirs).")
        return 1

    print("\nStatus: READY for both one-stage (RTAformer/UNO/OED) and two-stage training/evaluation.")
    return 0


def video_of(img: dict) -> str:
    """Video id of a COCO image entry, e.g. '001YG.mp4' for 'frames/001YG.mp4/000089.png'."""
    return img["file_name"].removeprefix("frames/").split("/")[0]


def first_videos(images: list[dict], num_videos: int) -> set[str]:
    """The first `num_videos` distinct videos in annotation order (the AG200 selection rule)."""
    ordered = list(dict.fromkeys(video_of(img) for img in images))
    return set(ordered[:num_videos])


def pack_ag_subset(root: Path, out: Path, num_videos: int) -> None:
    """Write an uncompressed tar of the full COCO JSONs plus the frames of the first
    `num_videos` videos per split, laid out as <root>/ so it unpacks into a usable --ag-path.
    Evaluate on it with run_rtaformer_eval.py --only-existing-frames."""
    ann_dir = root / "annotations"
    frames = []
    for split in ("train", "test"):
        data = json.loads((ann_dir / f"ag_{split}_coco_style.json").read_text(encoding="utf-8"))
        keep = first_videos(data["images"], num_videos)
        frames += [im["file_name"].removeprefix("frames/") for im in data["images"] if video_of(im) in keep]
    missing = [rel for rel in frames if not (root / "frames" / rel).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} frames missing under {root / 'frames'}, e.g. {missing[0]}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out, "w", dereference=True) as tar:  # annotations/ may be a symlink
        for name in REQUIRED_COCO + [n for n in PACK_EXTRAS if (ann_dir / n).exists()]:
            tar.add(ann_dir / name, arcname=f"annotations/{name}")
        for rel in frames:
            tar.add(root / "frames" / rel, arcname=f"frames/{rel}")
    print(f"Wrote {out}: {len(frames)} frames from {num_videos} videos per split ({out.stat().st_size / 1e9:.2f} GB)")


def build_ag_coco_subset(root: Path, out_dir: Path, num_videos: int = 200) -> None:
    """Create a small COCO-style subset (e.g. AG200) for fast local smoke tests."""
    ann_dir = root / "annotations"
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        src = ann_dir / f"ag_{split}_coco_style.json"
        if not src.exists():
            raise FileNotFoundError(f"Missing {src}")
        data = json.loads(src.read_text(encoding="utf-8"))
        keep_vids = first_videos(data["images"], num_videos)
        keep_imgs = [im for im in data["images"] if video_of(im) in keep_vids]
        keep_img_ids = {im["id"] for im in keep_imgs}
        keep_anns = [a for a in data.get("annotations", []) if a["image_id"] in keep_img_ids]
        subset = dict(data)
        subset["images"] = keep_imgs
        subset["annotations"] = keep_anns
        dst = out_dir / f"ag_{split}_coco_style_sub{num_videos}.json"
        dst.write_text(json.dumps(subset), encoding="utf-8")
        print(f"Wrote {dst}: {len(keep_vids)} videos, {len(keep_imgs)} frames, {len(keep_anns)} annotations")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Action Genome data or build smoke subset")
    parser.add_argument("--data-root", type=Path, default=Path("/mnt/f/DATA/VIDEO/action_genome"))
    parser.add_argument("--check", action="store_true", help="Verify dataset files and directories")
    parser.add_argument("--make-subset", type=int, default=0, help="Create COCO subset with N videos per split")
    parser.add_argument("--subset-out", type=Path, default=Path("data/ag200_annotations"))
    parser.add_argument("--pack", type=int, default=0, help="Tar JSONs + frames of N videos per split")
    parser.add_argument("--pack-out", type=Path, default=Path("data/ag200.tar"))
    args = parser.parse_args()

    if args.pack > 0:
        pack_ag_subset(args.data_root, args.pack_out, num_videos=args.pack)
        return 0
    if args.make_subset > 0:
        build_ag_coco_subset(args.data_root, args.subset_out, num_videos=args.make_subset)
        return 0
    return check_dataset(args.data_root)


if __name__ == "__main__":
    sys.exit(main())
