#!/usr/bin/env python3
"""List candidate Action Genome test clips for the README demo, using a fixed rule.

The rule is chosen before looking at any model output, so the demo is not picked by how well the
model does on it:
  * at least --min-frames annotated frames (longer clips show temporal behaviour),
  * at most --max-objects distinct non-person object classes (readable overlays),
  * ranked by the number of distinct predicates in the ground truth (most varied interactions first).

Example:
    python scripts/demo/select_demo_clip.py --ag-path /home/philipp/data/action_genome
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Rank AG test clips for the demo with a fixed rule")
    parser.add_argument("--ag-path", type=Path, default=Path("/home/philipp/data/action_genome"))
    parser.add_argument("--min-frames", type=int, default=50)
    parser.add_argument("--max-objects", type=int, default=6)
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args()

    ann_path = args.ag_path / "annotations" / "ag_test_coco_style.json"
    data = json.loads(ann_path.read_text())

    cats = {c["id"]: c["name"] for c in data["categories"]}
    # Relation values in the annotations index into rel_categories (attention 0-2, spatial 3-8, contact 9-25).
    rel_names = [r["name"] for r in data["rel_categories"]]
    vid_name = {v["id"]: v["name"] for v in data["videos"]}
    frames_per_vid = collections.Counter(im["video_id"] for im in data["images"])
    anns_by_img = collections.defaultdict(list)
    for a in data["annotations"]:
        anns_by_img[a["image_id"]].append(a)
    vid_of_img = {im["id"]: im["video_id"] for im in data["images"]}

    preds_per_vid: dict[int, set[str]] = collections.defaultdict(set)
    objs_per_vid: dict[int, set[str]] = collections.defaultdict(set)
    for img_id, anns in anns_by_img.items():
        vid = vid_of_img[img_id]
        for a in anns:
            if a["category_id"] != 1:  # 1 = person
                objs_per_vid[vid].add(cats[a["category_id"]])
            for key in ("attention_rel", "spatial_rel", "contact_rel"):
                for r in a[key]:
                    preds_per_vid[vid].add(rel_names[r])

    rows = []
    for vid, n_frames in frames_per_vid.items():
        if n_frames < args.min_frames or len(objs_per_vid[vid]) > args.max_objects:
            continue
        rows.append((len(preds_per_vid[vid]), n_frames, vid_name[vid], sorted(objs_per_vid[vid])))
    rows.sort(key=lambda r: (-r[0], -r[1], r[2]))

    print(f"{len(rows)} clips pass min_frames={args.min_frames}, max_objects={args.max_objects}")
    print(f"{'video':<22}{'frames':>7}{'predicate types':>17}  objects")
    for n_pred, n_frames, name, objs in rows[: args.top]:
        print(f"{name:<22}{n_frames:>7}{n_pred:>17}  {', '.join(objs)}")


if __name__ == "__main__":
    main()
