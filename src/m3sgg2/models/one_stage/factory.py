"""Unified factory for one-stage VidSGG models: RTAformer, OED, and UNO.

Every model retains exact upstream state_dict keys so official released
checkpoints load cleanly with strict=True.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Literal, Tuple

import torch
import torch.nn as nn

from m3sgg2.models.one_stage.oed import build_model as _build_oed
from m3sgg2.models.one_stage.rtaformer import build_model as _build_rtaformer
from m3sgg2.models.one_stage.uno import build_model as _build_uno

OneStageName = Literal["rtaformer", "oed", "uno"]


def default_rtaformer_args(**overrides: Any) -> SimpleNamespace:
    defaults = dict(
        stage="temporal",
        backbone="vit_base_patch14_dinov2",
        backbone_weights="",
        pretrained_backbone=True,
        position_embedding="sine",
        hidden_dim=256,
        dropout=0.1,
        nheads=8,
        dim_feedforward=2048,
        enc_layers=6,
        dec_layers_hopd=6,
        dec_layers_interaction=6,
        num_queries=100,
        num_ref_frames=4,
        num_obj_classes=36,
        num_attn_classes=3,
        num_spatial_classes=6,
        num_contacting_classes=17,
        aux_loss=True,
        use_nms_filter=False,
        thres_nms=0.7,
        nms_alpha=1.0,
        nms_beta=0.5,
        set_cost_bbox=2.5,
        set_cost_giou=1.0,
        set_cost_obj_class=1.0,
        set_cost_rel_class=1.0,
        bbox_loss_coef=2.5,
        giou_loss_coef=1.0,
        obj_loss_coef=1.0,
        rel_loss_coef=2.0,
        contrastive_loss_coef=0.1,
        contrastive_temp=0.1,
        alpha=0.5,
        eos_coef=0.1,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def default_oed_args(**overrides: Any) -> SimpleNamespace:
    defaults = dict(
        dataset_file="ag_multi",
        dsgg_task="sgdet",
        backbone="resnet50",
        pretrained_backbone=True,
        dilation=False,
        masks=False,
        lr_backbone=1e-5,
        position_embedding="sine",
        hidden_dim=256,
        dropout=0.1,
        nheads=8,
        dim_feedforward=2048,
        enc_layers=6,
        dec_layers_hopd=3,
        dec_layers_interaction=3,
        dec_layers_temporal=3,
        pre_norm=False,
        num_queries=100,
        num_ref_frames=2,
        num_obj_classes=36,
        num_attn_classes=3,
        num_spatial_classes=6,
        num_contacting_classes=17,
        subject_category_id=1,
        aux_loss=True,
        use_matching=False,
        use_matched_query=False,
        temporal_feature_encoder=False,
        instance_temporal_interaction=False,
        relation_temporal_interaction=False,
        query_temporal_interaction=True,
        temporal_embed_head=True,
        obj_reweight=False,
        verb_reweight=False,
        use_static_weights=False,
        queue_size=4704,
        p_obj=0.7,
        p_verb=0.7,
        action_focal_loss_alpha=0.5,
        action_focal_loss_gamma=2.0,
        num_verb_classes=117,
        ag_path="/mnt/f/DATA/VIDEO/action_genome",
        use_nms_filter=False,
        thres_nms=0.7,
        nms_alpha=1.0,
        nms_beta=0.5,
        set_cost_class=1.0,
        set_cost_bbox=2.5,
        set_cost_giou=1.0,
        set_cost_obj_class=1.0,
        set_cost_rel_class=1.0,
        set_cost_matching=1.0,
        bbox_loss_coef=2.5,
        giou_loss_coef=1.0,
        obj_loss_coef=1.0,
        rel_loss_coef=2.0,
        matching_loss_coef=1.0,
        alpha=0.5,
        eos_coef=0.1,
        fuse_semantic_pos=False,
        separate_query=False,
        one_dec=False,
        one_temp=False,
        no_update_pair=False,
        seq_sort=False,
        use_high_resolution_relation_feature_map=False,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def default_uno_args(**overrides: Any) -> SimpleNamespace:
    defaults = dict(
        dsgg_task="sgdet",
        use_pointer_matching=True,
        dino_version="v2",
        dino_type="vit_small",
        dino_layer=11,
        img_size=518,
        backbone_weights="",
        use_pos_slot=False,
        slot_iters=3,
        num_object_slots=80,
        num_relation_slots=64,
        slot_hidden_dim=256,
        pointer_temperature=0.05,
        use_matched_query=False,
        num_obj_classes=36,
        num_attn_classes=3,
        num_spatial_classes=6,
        num_contacting_classes=17,
        aux_loss=True,
        use_matching=False,
        use_nms_filter=False,
        thres_nms=0.7,
        nms_alpha=1.0,
        nms_beta=0.5,
        set_cost_bbox=2.5,
        set_cost_giou=1.0,
        set_cost_obj_class=1.0,
        set_cost_rel_class=1.0,
        set_cost_pointer=20.0,
        set_cost_matching=1.0,
        bbox_loss_coef=2.5,
        giou_loss_coef=1.0,
        obj_loss_coef=1.0,
        rel_loss_coef=2.0,
        pointer_loss_coef=1.0,
        matching_loss_coef=1.0,
        alpha=0.5,
        eos_coef=0.1,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def build_one_stage_model(
    name: OneStageName, **overrides: Any
) -> Tuple[nn.Module, nn.Module, dict]:
    """Build `(model, criterion, postprocessors)` for `rtaformer`, `oed`, or `uno`."""
    key = name.lower().strip()
    if key == "rtaformer":
        return _build_rtaformer(default_rtaformer_args(**overrides))
    if key == "oed":
        return _build_oed(default_oed_args(**overrides))
    if key == "uno":
        return _build_uno(default_uno_args(**overrides))
    raise ValueError(f"Unknown one-stage model '{name}'. Expected one of: rtaformer, oed, uno")
