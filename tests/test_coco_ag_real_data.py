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


CKPT_DIRS = [
    os.environ.get("M3SGG2_CKPT_DIR", ""),
    "~/data/checkpoints/rtaformer",
    "/mnt/f/DATA/VIDEO/checkpoints/rtaformer",
]
CKPT = next(
    (p for d in CKPT_DIRS if d and (p := Path(d).expanduser() / "temporal_ViT-S.pth").exists()),
    None,
)


@pytest.mark.skipif(CKPT is None, reason="official temporal_ViT-S.pth not found")
def test_evaluators_agree_on_real_rtaformer_predictions():
    """Run the released checkpoint on real test frames; both evaluators must give equal numbers."""
    from m3sgg2.evaluation.action_genome import ActionGenomeEvaluator, frame_from_coco_ag
    from m3sgg2.models.one_stage.rtaformer.evaluate_recall import BasicSceneGraphEvaluator
    from m3sgg2.utils.device import resolve_device

    device = resolve_device("auto")
    model, _, post = build_one_stage_model(
        "rtaformer",
        stage="temporal",
        backbone="vit_small_patch14_dinov2",
        pretrained_backbone=False,
        num_ref_frames=4,
        device=str(device),
    )
    state = torch.load(CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(
        {k.removeprefix("module."): v for k, v in state.get("model", state).items()}
    )
    model.to(device).eval()

    ds = build_ag_multi("val", SimpleNamespace(ag_path=str(AG_PATH), num_ref_frames=4, eval=True))
    up = {c: BasicSceneGraphEvaluator(constraint=c) for c in ("with", "no")}
    ours = {c: ActionGenomeEvaluator(mode="sgdet", constraint=c) for c in ("with", "no")}
    with torch.no_grad():
        for i in range(24):  # the first test video(s)
            img, target = ds[i]
            out = model(batch(img).to(device))
            pred = post["dsgg"](out, target["orig_size"][None].to(device))[0]
            for c, upstream in up.items():
                upstream.evaluate_scene_graph([target], [pred])
                ours[c].evaluate_frame(*frame_from_coco_ag(target, pred))
    for c, upstream in up.items():
        got = ours[c].summarize()
        for key, value in upstream.print_stats().items():
            assert got[key] == pytest.approx(100.0 * float(value), abs=1e-6), f"{c} {key}"


def test_spatial_cache_reproduces_live_clips(tmp_path):
    """Cached states (float16) through forward_from_states must match the live image path."""
    from m3sgg2.datasets.rtaformer_cache import CachedClipDataset, build_cache

    torch.manual_seed(0)
    model, _, _ = build_one_stage_model("rtaformer", stage="temporal", num_ref_frames=4, **TINY_RTA)
    model.eval()
    build_cache(model, AG_PATH, "test", tmp_path, "cpu", batch_size=4, num_workers=0, max_videos=1)
    cached = CachedClipDataset(tmp_path, num_ref_frames=4)
    live = build_ag_multi("val", SimpleNamespace(ag_path=str(AG_PATH), num_ref_frames=4, eval=True))
    for i in (0, 5):  # video start (references clamp to the edge) and mid-video
        ins, rel, target = cached[i]
        img, live_target = live[i]
        assert target["img_path"] == live_target["img_path"]
        with torch.no_grad():
            got = model.forward_from_states(ins[None], rel[None])
            want = model(batch(img))
        for key in (
            "pred_obj_logits",
            "pred_obj_boxes",
            "pred_attn_logits",
            "pred_contacting_logits",
        ):
            torch.testing.assert_close(
                got[key], want[key], rtol=0, atol=2e-2, msg=f"{key} frame {i}"
            )
