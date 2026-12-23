"""Probes on real Action Genome frames: coco_ag targets are well formed and every model trains on them.

Needs the COCO JSONs plus frames of at least the first videos per split (e.g. the AG200 pack from
scripts/data/prepare_action_genome.py --pack 200). Set M3SGG2_AG_PATH, or put the data at one of
the default locations; otherwise the module is skipped.
"""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from m3sgg2.datasets.coco_ag import build_ag_multi, build_ag_single, build_ag_single_prev
from m3sgg2.models.one_stage import build_one_stage_model
from m3sgg2.models.one_stage.common.misc import NestedTensor
from tests.test_one_stage_training_step import (
    TINY_OED,
    TINY_RTA,
    TINY_UNO,
    rtaformer_pair_loss,
    run_steps,
    weighted_loss,
)

CANDIDATES = [
    os.environ.get("M3SGG2_AG_PATH", ""),
    "~/data/action_genome",
    "/home/philipp/data/action_genome",
]
AG_PATH = next(
    (
        Path(c).expanduser()
        for c in CANDIDATES
        if c and (Path(c).expanduser() / "annotations" / "ag_test_coco_style.json").exists()
    ),
    None,
)
pytestmark = pytest.mark.skipif(
    AG_PATH is None, reason="Action Genome data not found (set M3SGG2_AG_PATH)"
)
IMG = 518


def ds_args(num_ref_frames: int = 4) -> SimpleNamespace:
    return SimpleNamespace(ag_path=str(AG_PATH), num_ref_frames=num_ref_frames, eval=False)


@pytest.fixture(scope="module")
def single_val():
    return build_ag_single("val", ds_args())


def batch(*frames: torch.Tensor) -> NestedTensor:
    x = torch.stack(frames)
    return NestedTensor(x, torch.zeros(x.shape[0], IMG, IMG, dtype=torch.bool))


def test_targets_are_well_formed(single_val):
    for i in range(50):
        img, t = single_val[i]
        n = len(t["obj_labels"])
        assert img.shape == (3, IMG, IMG)
        assert t["labels"][0] == 1, "person must come first"
        assert ((t["boxes"] >= 0) & (t["boxes"] <= 1)).all(), "boxes must be normalised cxcywh"
        assert torch.equal(t["obj_labels"], t["labels"][1:])
        assert torch.equal(t["obj_boxes"], t["boxes"][1:])
        assert torch.equal(t["sub_boxes"], t["boxes"][:1].expand(n, 4))
        assert torch.equal(t["sub_labels"], torch.ones(n, dtype=torch.int64))
        assert t["attn_labels"].shape == (n, 3) and t["attn_labels"].sum(1).eq(1).all()
        assert t["spatial_labels"].shape == (n, 6) and t["contacting_labels"].shape == (n, 17)


def test_rtaformer_spatial_trains_on_real_pair():
    torch.manual_seed(0)
    img, (cur, prev) = build_ag_single_prev("train", ds_args())[0]
    model, criterion, _ = build_one_stage_model("rtaformer", stage="spatial", **TINY_RTA)
    model.train()
    unmoved, frozen_moved = run_steps(
        model, lambda: rtaformer_pair_loss(model, criterion, batch(img[:3], img[3:]), [cur], [prev])
    )
    assert unmoved == [], unmoved
    assert frozen_moved == []


def test_rtaformer_temporal_trains_on_real_clip():
    torch.manual_seed(0)
    # Frames are [cur, -2, -1, +1, +2]. The relation-delta branch uses cur minus the -1 frame; on a
    # video's first frame that offset clamps to cur itself, the delta is 0 and the branch gets no
    # gradient (upstream behaviour). Index 5 sits mid-video, so the -1 frame is a different image.
    img, target = build_ag_multi("train", ds_args(num_ref_frames=4))[5]
    assert img.shape == (3 * 5, IMG, IMG)
    assert not torch.equal(img[:3], img[6:9]), "pick a frame with a real previous frame"
    model, criterion, _ = build_one_stage_model(
        "rtaformer", stage="temporal", num_ref_frames=4, **TINY_RTA
    )
    for name, p in model.named_parameters():
        p.requires_grad = "temporal" in name
    model.train()
    model.set_frozen_spatial_eval()
    unmoved, frozen_moved = run_steps(
        model, lambda: weighted_loss(criterion(model(batch(img)), [target]), criterion.weight_dict)
    )
    assert unmoved == [], unmoved
    assert frozen_moved == []


@pytest.mark.parametrize(
    "name,kwargs",
    [
        ("oed", {"dataset_file": "ag_single", "num_queries": 8, **TINY_OED}),
        ("uno", {**TINY_UNO, "img_size": IMG}),
    ],
)
def test_single_frame_models_train_on_real_frame(single_val, name, kwargs):
    torch.manual_seed(0)
    img, target = single_val[0]
    model, criterion, _ = build_one_stage_model(name, **kwargs)
    model.train()
    unmoved, frozen_moved = run_steps(
        model, lambda: weighted_loss(criterion(model(batch(img)), [target]), criterion.weight_dict)
    )
    assert unmoved == [], unmoved
    assert frozen_moved == []
