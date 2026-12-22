"""Unified model registry separating one-stage and two-stage VidSGG families."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Optional


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: Literal["one_stage", "two_stage"]
    upstream_repo: Optional[str]
    arxiv: Optional[str]
    default_backbone: str
    ag_sgdet_wc_r20: Optional[float]
    ag_sgdet_wc_mr20: Optional[float]
    status: Literal["target_sota", "reference", "planned", "unreleased_upstream"]


MODEL_REGISTRY: Dict[str, ModelSpec] = {
    "rtaformer": ModelSpec(
        name="rtaformer",
        family="one_stage",
        upstream_repo="https://github.com/sejong-rcv/RTAformer",
        arxiv="2610.20091",
        default_backbone="vit_base_patch14_dinov2",
        ag_sgdet_wc_r20=52.9,
        ag_sgdet_wc_mr20=38.3,
        status="target_sota",
    ),
    "uno": ModelSpec(
        name="uno",
        family="one_stage",
        upstream_repo="https://github.com/Fsoft-AIC/UNO",
        arxiv="2509.06165",
        default_backbone="vit_large_patch14_dinov2",
        ag_sgdet_wc_r20=45.2,
        ag_sgdet_wc_mr20=None,
        status="reference",
    ),
    "oed": ModelSpec(
        name="oed",
        family="one_stage",
        upstream_repo="https://github.com/guanw-pku/OED",
        arxiv="2405.16925",
        default_backbone="resnet50",
        ag_sgdet_wc_r20=40.9,
        ag_sgdet_wc_mr20=27.4,
        status="reference",
    ),
    "diffvsgg": ModelSpec(
        name="diffvsgg",
        family="two_stage",
        upstream_repo="https://github.com/kagawa588/DiffVsgg",
        arxiv="2503.13957",
        default_backbone="resnet50_detr",
        ag_sgdet_wc_r20=41.9,
        ag_sgdet_wc_mr20=27.3,
        status="unreleased_upstream",
    ),
    "impartail_sttran": ModelSpec(
        name="impartail_sttran",
        family="two_stage",
        upstream_repo="https://github.com/rohithpeddi/ImparTail",
        arxiv="2411.13059",
        default_backbone="faster_rcnn_r101",
        ag_sgdet_wc_r20=25.6,
        ag_sgdet_wc_mr20=21.5,
        status="reference",
    ),
    "tempura": ModelSpec(
        name="tempura",
        family="two_stage",
        upstream_repo="https://github.com/sayaknag/unbiasedSGG",
        arxiv="2304.00733",
        default_backbone="faster_rcnn_r101",
        ag_sgdet_wc_r20=33.4,
        ag_sgdet_wc_mr20=22.6,
        status="reference",
    ),
    "sttran": ModelSpec(
        name="sttran",
        family="two_stage",
        upstream_repo="https://github.com/yrcong/STTran",
        arxiv="2107.12309",
        default_backbone="faster_rcnn_r101",
        ag_sgdet_wc_r20=34.1,
        ag_sgdet_wc_mr20=20.8,
        status="reference",
    ),
}


def get_model_spec(name: str) -> ModelSpec:
    key = name.lower().strip()
    if key not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model '{name}'. Available: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[key]
