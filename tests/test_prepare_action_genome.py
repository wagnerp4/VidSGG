"""Tests for the AG subset selection and packing in scripts/data/prepare_action_genome.py."""

import importlib.util
import json
import tarfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "data" / "prepare_action_genome.py"
spec = importlib.util.spec_from_file_location("prepare_action_genome", SCRIPT)
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)


def fake_ag(root: Path, videos_per_split: int = 3, frames_per_video: int = 2) -> None:
    (root / "annotations").mkdir(parents=True)
    (root / "annotations" / "object_classes.txt").write_text("person\n")
    for split in ("train", "test"):
        images = []
        for v in range(videos_per_split):
            for f in range(frames_per_video):
                rel = f"{split}{v}.mp4/{f:06d}.png"
                images.append({"id": len(images), "file_name": f"frames/{rel}"})
                (root / "frames" / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / "frames" / rel).write_bytes(b"png")
        doc = {"images": images, "annotations": [], "categories": []}
        (root / "annotations" / f"ag_{split}_coco_style.json").write_text(json.dumps(doc))


def test_first_videos_keeps_annotation_order():
    imgs = [{"file_name": f"frames/{v}.mp4/0.png"} for v in ["b", "b", "a", "c", "a"]]
    assert prep.first_videos(imgs, 2) == {"b.mp4", "a.mp4"}


def test_pack_ag_subset_contains_jsons_and_first_videos(tmp_path):
    root = tmp_path / "ag"
    fake_ag(root)
    out = tmp_path / "ag2.tar"
    prep.pack_ag_subset(root, out, num_videos=2)
    with tarfile.open(out) as tar:
        names = set(tar.getnames())
    assert "annotations/ag_train_coco_style.json" in names
    assert "annotations/object_classes.txt" in names
    frames = {n for n in names if n.startswith("frames/")}
    assert len(frames) == 2 * 2 * 2  # splits x videos x frames
    assert not any("train2.mp4" in n or "test2.mp4" in n for n in frames)


def test_pack_ag_subset_refuses_missing_frames(tmp_path):
    root = tmp_path / "ag"
    fake_ag(root)
    (root / "frames" / "test1.mp4" / "000001.png").unlink()
    with pytest.raises(FileNotFoundError, match="1 frames missing"):
        prep.pack_ag_subset(root, tmp_path / "x.tar", num_videos=2)
