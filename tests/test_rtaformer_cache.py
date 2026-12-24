import json

import numpy as np
import torch

from m3sgg2.datasets.rtaformer_cache import CachedClipDataset


def tiny_cache(path, frames_per_video=(3, 2, 4, 1, 2)):
    image_ids, video_ids, videos = [], [], {}
    for v, n in enumerate(frames_per_video):
        ids = [100 * v + i for i in range(n)]
        image_ids += ids
        video_ids += [v] * n
        videos[str(v)] = ids
    np.save(path / "states.npy", np.zeros((len(image_ids), 2, 3, 4), dtype=np.float16))
    torch.save([{"row": r} for r in range(len(image_ids))], path / "targets.pt")
    index = {"image_ids": image_ids, "video_ids": video_ids, "videos": videos, "num_queries": 3, "d_model": 4}
    (path / "index.json").write_text(json.dumps(index))
    return CachedClipDataset(path, num_ref_frames=4)


def test_video_split_keeps_whole_videos_and_clips_inside(tmp_path):
    ds = tiny_cache(tmp_path)
    train, held, held_vids = ds.video_split(0.4, seed=3)
    assert len(held_vids) == 2
    assert sorted(train + held) == list(range(len(ds)))
    held_set = set(held)
    for r in held:
        assert str(ds.index["video_ids"][r]) in held_vids
        assert set(ds.clip_rows(r)) <= held_set
    assert ds.video_split(0.4, seed=3) == (train, held, held_vids)
    assert ds.video_split(0.0) == (list(range(len(ds))), [], [])
