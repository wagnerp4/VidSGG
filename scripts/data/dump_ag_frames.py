#!/usr/bin/env python3
"""Parallel ffmpeg frame extractor for Action Genome sampled frames.

Replaces the original single-threaded ActionGenome/tools/dump_frames.py (~12h)
with a multiprocessing worker pool extracting only the frames listed in
annotations/frame_list.txt (or a subset of videos via --from-coco-json / --max-videos).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
from tqdm import tqdm


def extract_video_frames(task: tuple[Path, Path, list[str], bool]) -> tuple[str, int, str | None]:
    video_path, out_dir, frame_names, all_frames = task
    if not video_path.exists():
        return video_path.name, 0, "missing_video"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not all_frames and all((out_dir / fn).exists() for fn in frame_names):
        return video_path.name, len(frame_names), None

    if all_frames:
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", str(video_path),
            "-start_number", "1",
            str(out_dir / "%06d.png"),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            return video_path.name, 0, res.stderr.strip()
        return video_path.name, len(list(out_dir.glob("*.png"))), None

    tmp_dir = out_dir / "_tmp"
    tmp_dir.mkdir(exist_ok=True)
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-i", str(video_path),
        "-start_number", "1",
        str(tmp_dir / "%06d.png"),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return video_path.name, 0, res.stderr.strip()

    kept = 0
    needed = set(frame_names)
    for f in tmp_dir.iterdir():
        if f.name in needed:
            f.replace(out_dir / f.name)
            kept += 1
        else:
            f.unlink()
    try:
        tmp_dir.rmdir()
    except OSError:
        pass
    return video_path.name, kept, None


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel Action Genome frame extractor")
    parser.add_argument("--data-root", type=Path, default=Path("/home/philipp/data/action_genome"))
    parser.add_argument("--frames-out", type=Path, default=None, help="Output frames dir (default: <data-root>/frames)")
    parser.add_argument("--from-coco-json", type=Path, default=None, help="Restrict extraction to videos appearing in a COCO JSON (e.g. ag_test_coco_style.json)")
    parser.add_argument("--max-videos", type=int, default=0, help="Extract at most N videos (0 = all)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 8) // 2))
    parser.add_argument("--all-frames", action="store_true")
    args = parser.parse_args()

    vid_dir = args.data_root / "videos"
    frame_list = args.data_root / "annotations" / "frame_list.txt"
    out_root = args.frames_out or (args.data_root / "frames")
    out_root.mkdir(parents=True, exist_ok=True)

    by_video: dict[str, list[str]] = defaultdict(list)
    with frame_list.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            vid, frm = line.split("/")
            by_video[vid].append(frm)

    if args.from_coco_json:
        data = json.loads(args.from_coco_json.read_text(encoding="utf-8"))
        keep_order = []
        seen = set()
        for img in data.get("images", []):
            fn = img["file_name"].removeprefix("frames/")
            vid = fn.split("/")[0]
            if vid not in seen and vid in by_video:
                seen.add(vid)
                keep_order.append(vid)
        video_keys = keep_order
    else:
        video_keys = sorted(by_video.keys())

    if args.max_videos > 0:
        video_keys = video_keys[: args.max_videos]

    tasks = [
        (vid_dir / vid, out_root / vid, by_video[vid], args.all_frames)
        for vid in video_keys
    ]

    total_kept = 0
    errors = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(extract_video_frames, t) for t in tasks]
        for fut in tqdm(as_completed(futs), total=len(futs), desc=f"Extracting {len(tasks)} AG videos"):
            vid, kept, err = fut.result()
            total_kept += kept
            if err:
                errors += 1
                if errors <= 10:
                    tqdm.write(f"[ERR] {vid}: {err}")

    print(f"Done! Extracted {total_kept} frames across {len(tasks)} videos (errors={errors}).")


if __name__ == "__main__":
    main()
