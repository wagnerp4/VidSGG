"""Tests for ImparTail curriculum loss-masking and config/registry."""

from pathlib import Path
import torch

from m3sgg2.config.schema import ExperimentConfig
from m3sgg2.models.registry import MODEL_REGISTRY, get_model_spec
from m3sgg2.models.two_stage.impartail_loss import ImparTailCurriculumLoss


def test_impartail_schedule_and_tail_preservation():
    # 6 classes: classes 0,1,2 are tail (low counts), classes 3,4,5 are head (high counts)
    counts = torch.tensor([10.0, 20.0, 30.0, 500.0, 1000.0, 2000.0])
    crit = ImparTailCurriculumLoss(
        class_counts=counts,
        total_epochs=11,
        min_keep_ratio=0.1,
        max_keep_ratio=1.0,
        warmup_epochs=1,
    )
    assert crit.keep_ratio_for_epoch(0) == 1.0
    assert abs(crit.keep_ratio_for_epoch(10) - 0.1) < 1e-6

    # Tail targets must ALWAYS be retained with mask=1.0 even at the final epoch
    tail_targets = torch.tensor([0, 1, 2, 0, 1, 2])
    gen = torch.Generator().manual_seed(0)
    mask = crit.sample_mask(tail_targets, epoch=10, generator=gen)
    assert torch.all(mask == 1.0)

    # Head targets should be heavily masked at final epoch (keep ~10%)
    head_targets = torch.full((1000,), 5, dtype=torch.long)
    mask_head = crit.sample_mask(head_targets, epoch=10, generator=gen)
    assert 0.05 < mask_head.mean().item() < 0.16


def test_config_loads_rtaformer_yaml():
    cfg_path = Path(__file__).parent.parent / "configs" / "rtaformer_vit_b14.yaml"
    cfg = ExperimentConfig.from_yaml(cfg_path)
    assert cfg.model.name == "rtaformer"
    assert cfg.model.backbone == "vit_base_patch14_dinov2"
    assert cfg.train.lr_drop == (7,)


def test_model_registry_has_sota_entries():
    spec = get_model_spec("rtaformer")
    assert spec.family == "one_stage"
    assert spec.ag_sgdet_wc_r20 == 52.9
    for name in ("rtaformer", "uno", "oed", "impartail_sttran", "sttran", "tempura"):
        assert name in MODEL_REGISTRY
