"""End-to-end forward-pass smoke tests for ported RTAformer, OED, and UNO models."""

import os
from pathlib import Path
import pytest
import torch

from m3sgg2.models.one_stage import build_one_stage_model
from m3sgg2.models.one_stage.common.misc import NestedTensor


def test_rtaformer_spatial_forward_pass():
    model, criterion, postprocessors = build_one_stage_model(
        "rtaformer",
        stage="spatial",
        backbone="vit_small_patch14_dinov2",
        pretrained_backbone=False,
        dec_layers_hopd=2,
        dec_layers_interaction=2,
        enc_layers=2,
        num_queries=16,
        device="cpu",
    )
    model.eval()
    x = torch.randn(1, 3, 518, 518)
    mask = torch.zeros(1, 518, 518, dtype=torch.bool)
    with torch.no_grad():
        out = model(NestedTensor(x, mask))
    # 37 AG object classes (incl. background) + 1 DETR no-object class = 38
    assert out["pred_obj_logits"].shape == (1, 16, 38)
    assert out["pred_sub_boxes"].shape == (1, 16, 4)
    assert out["pred_obj_boxes"].shape == (1, 16, 4)
    assert out["pred_attn_logits"].shape == (1, 16, 4)
    assert out["pred_spatial_logits"].shape == (1, 16, 6)
    assert out["pred_contacting_logits"].shape == (1, 16, 17)
    assert "dsgg" in postprocessors


def test_rtaformer_temporal_forward_pass():
    model, criterion, postprocessors = build_one_stage_model(
        "rtaformer",
        stage="temporal",
        backbone="vit_small_patch14_dinov2",
        pretrained_backbone=False,
        dec_layers_hopd=2,
        dec_layers_interaction=2,
        enc_layers=2,
        num_queries=16,
        num_ref_frames=2,
        device="cpu",
    )
    model.eval()
    # Temporal batch: channels packed as [B, 3 * (1 + num_ref_frames), H, W]
    x = torch.randn(1, 3 * 3, 518, 518)
    mask = torch.zeros(1, 518, 518, dtype=torch.bool)
    with torch.no_grad():
        out = model(NestedTensor(x, mask))
    assert out["pred_obj_logits"].shape == (1, 16, 38)
    assert out["pred_attn_logits"].shape == (1, 16, 4)
    assert out["pred_spatial_logits"].shape == (1, 16, 6)
    assert out["pred_contacting_logits"].shape == (1, 16, 17)


def test_oed_spatial_and_temporal_forward_pass():
    model_s, _, _ = build_one_stage_model(
        "oed",
        dataset_file="ag_single",
        dsgg_task="sgdet",
        backbone="resnet50",
        pretrained_backbone=False,
        enc_layers=1,
        dec_layers_hopd=1,
        dec_layers_interaction=1,
        num_queries=16,
        device="cpu",
    )
    model_s.eval()
    x = torch.randn(1, 3, 224, 224)
    mask = torch.zeros(1, 224, 224, dtype=torch.bool)
    with torch.no_grad():
        out_s = model_s(NestedTensor(x, mask))
    assert out_s["pred_obj_logits"].shape == (1, 16, 38)
    assert out_s["pred_contacting_logits"].shape == (1, 16, 17)

    model_t, _, _ = build_one_stage_model(
        "oed",
        dataset_file="ag_multi",
        dsgg_task="sgdet",
        backbone="resnet50",
        pretrained_backbone=False,
        enc_layers=1,
        dec_layers_hopd=1,
        dec_layers_interaction=1,
        dec_layers_temporal=1,
        num_queries=100,
        num_ref_frames=2,
        device="cpu",
    )
    model_t.eval()
    x_t = torch.randn(3, 3, 224, 224)
    mask_t = torch.zeros(3, 224, 224, dtype=torch.bool)
    with torch.no_grad():
        out_t = model_t(NestedTensor(x_t, mask_t))
    assert out_t["pred_obj_logits"].shape == (1, 100, 38)
    assert out_t["pred_contacting_logits"].shape == (1, 100, 17)


def test_uno_pointer_sgdet_forward_pass():
    model, criterion, postprocessors = build_one_stage_model(
        "uno",
        use_pointer_matching=True,
        dino_type="vit_small",
        dino_layer=11,
        img_size=224,
        num_object_slots=16,
        num_relation_slots=12,
        slot_iters=2,
        slot_hidden_dim=128,
        device="cpu",
    )
    model.eval()
    x = torch.randn(1, 3, 224, 224)
    mask = torch.zeros(1, 224, 224, dtype=torch.bool)
    with torch.no_grad():
        out = model(NestedTensor(x, mask))
    assert out["pred_logits"].shape == (1, 16, 38)
    assert out["pred_boxes"].shape == (1, 16, 4)
    assert out["pred_attn_logits"].shape == (1, 12, 4)
    assert out["pred_spatial_logits"].shape == (1, 12, 6)
    assert out["pred_contacting_logits"].shape == (1, 12, 17)
    assert out["pred_sidx"].shape == (1, 12, 16)
    assert out["pred_oidx"].shape == (1, 12, 16)


def test_rtaformer_official_checkpoint_strict_load():
    """Verify exact state_dict compatibility against official RTAformer temporal_ViT-S.pth if present."""
    dirs = [os.environ.get("M3SGG2_CKPT_DIR", ""), "~/data/checkpoints/rtaformer", "/mnt/f/DATA/VIDEO/checkpoints/rtaformer"]
    found = [Path(d).expanduser() / "temporal_ViT-S.pth" for d in dirs if d]
    ckpt_path = next((p for p in found if p.exists()), None)
    if ckpt_path is None:
        pytest.skip("Official RTAformer temporal_ViT-S.pth checkpoint not downloaded locally")

    model, _, _ = build_one_stage_model(
        "rtaformer",
        stage="temporal",
        backbone="vit_small_patch14_dinov2",
        pretrained_backbone=False,
        enc_layers=6,
        dec_layers_hopd=6,
        dec_layers_interaction=6,
        num_queries=100,
        num_ref_frames=4,
        device="cpu",
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model"] if "model" in ckpt else ckpt
    # Strip DDP 'module.' prefix if present
    state = {k.removeprefix("module."): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert len(missing) == 0, f"Missing keys: {missing[:10]}"
    assert len(unexpected) == 0, f"Unexpected keys: {unexpected[:10]}"
