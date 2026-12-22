#!/usr/bin/env python3
"""Parallel ffmpeg frame extractor for Action Genome sampled frames.

Replaces the original single-threaded ActionGenome/tools/dump_frames.py (~12h)
with a multiprocessing worker pool extracting only the frames listed in
annotations/frame_list.txt (or all frames with --all-frames).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import subprocess
from tqdm import tqdm


def extract_video_frames(task: tuple[Path, Path, list[str], bool]) -> tuple[str, int, str | None]:
    video_path, out_dir, frame_names, all_frames = task
    if not video_path.exists():
        return video_path.name, 0, "missing_video"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Skip if all requested frames already exist
    if not all_frames and all((out_dir / fn).exists() for fn in frame_names):
        return video_path.name, len(frame_names), None

    if all_frames:
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", str(video_path),
            str(out_dir / "%06d.png"),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            return video_path.name, 0, res.stderr.strip()
        return video_path.name, len(list(out_dir.glob("*.png"))), None

    # Extract only needed frame indices using select filter (1-indexed filenames in AG -> 0-indexed ffmpeg n)
    indices = sorted({int(Path(fn).stem) - 1 for fn in frame_names})
    # For safety and exact frame numbering matching official Action Genome toolkit,
    # dump to a temp pattern then keep only annotated frames.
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
    parser.add_argument("--data-root", type=Path, required=True, help="Root containing videos/ and annotations/frame_list.txt")
    parser.add_argument("--frames-out", type=Path, default=None, help="Output frames dir (default: <data-root>/frames; tip: use native ext4 on WSL)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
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

    tasks = [
        (vid_dir / vid, out_root / vid, frms, args.all_frames)
        for vid, frms in sorted(by_video.items())
    ]

    total_kept = 0
    errors = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(extract_video_frames, t) for t in tasks]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Extracting AG frames"):
            vid, kept, err = fut.result()
            total_kept += kept
            if err:
                errors += 1
                tqdm.write(f"[ERR] {vid}: {err}")

    print(f"Done! Extracted {total_kept} frames across {len(tasks)} videos (errors={errors}).")


if __name__ == "__main__":
    main()
