from types import SimpleNamespace

import torch
import torch.nn.functional as F

from m3sgg2.models.one_stage.common.impartail import PartialAnnotationSampler, curriculum_ratio
from m3sgg2.models.one_stage.rtaformer.dsgg_multi_sgdet import SetCriterionDSGG


def multi_hot(rows, n):
    out = torch.zeros(len(rows), n)
    for i, cols in enumerate(rows):
        out[i, cols] = 1
    return out


def target(attn, spatial, contacting):
    return {"attn_labels": multi_hot(attn, 3), "spatial_labels": multi_hot(spatial, 6),
            "contacting_labels": multi_hot(contacting, 17)}


def test_keep_probs_flatten_the_class_distribution():
    counts = {"attn": torch.tensor([900.0, 90.0, 10.0]), "spatial": torch.ones(6), "contacting": torch.ones(17)}
    p = PartialAnnotationSampler(counts).keep_probs(0.4)["attn"]
    # budget 0.4 * 1000 / 3 = 133.3 per class: the tail keeps everything, the head ~15%
    assert torch.allclose(p, torch.tensor([133.33 / 900, 1.0, 1.0]), atol=1e-3)
    assert curriculum_ratio(0) == 0.4 and curriculum_ratio(1) == curriculum_ratio(5) == 0.1


def test_sample_only_drops_positives():
    t = target([[0], [1], [2]], [[0, 2], [1], [5]], [[3], [3, 4], [16]])
    sampler = PartialAnnotationSampler.from_targets([t])
    out = sampler.sample(t, 0.1, generator=torch.Generator().manual_seed(0))
    for f in ("attn", "spatial", "contacting"):
        assert ((out[f"{f}_kept_labels"] == 1) <= (t[f"{f}_labels"] == 1)).all()
    assert "attn_kept_labels" not in t


def relation_losses(targets, outputs):
    args = SimpleNamespace(num_attn_classes=3, num_spatial_classes=6, num_contacting_classes=17, alpha=0.5)
    criterion = SetCriterionDSGG(37, 4, matcher=None, weight_dict={}, eos_coef=0.1, losses=[], args=args)
    indices = [(torch.arange(len(t["attn_labels"])), torch.arange(len(t["attn_labels"]))) for t in targets]
    return criterion.loss_relation_labels(outputs, targets, indices, 1)


def test_criterion_masks_dropped_pairs():
    torch.manual_seed(0)
    outputs = {"pred_attn_logits": torch.randn(1, 4, 4), "pred_spatial_logits": torch.randn(1, 4, 6),
               "pred_contacting_logits": torch.randn(1, 4, 17)}
    t = target([[0], [1], [2]], [[0], [1], [2]], [[3], [4], [5]])
    full = relation_losses([t], outputs)
    kept_all = {**t, **{f"{f}_kept_labels": t[f"{f}_labels"] for f in ("attn", "spatial", "contacting")}}
    for k, v in relation_losses([kept_all], outputs).items():
        assert torch.allclose(v, full[k])

    no_pair1 = dict(kept_all, attn_kept_labels=t["attn_labels"] * torch.tensor([[1.0], [0.0], [1.0]]))
    expected = F.cross_entropy(outputs["pred_attn_logits"][0, [0, 2]], torch.tensor([0, 2]))
    assert torch.allclose(relation_losses([no_pair1], outputs)["loss_attn_ce"], expected)


def test_ignore_mode_marks_hidden_positives():
    t = target([[0], [1], [2]], [[0, 2], [1], [5]], [[3], [3, 4], [16]])
    sampler = PartialAnnotationSampler.from_targets([t], hidden="ignore")
    out = sampler.sample(t, 0.1, generator=torch.Generator().manual_seed(0))
    for f in ("attn", "spatial", "contacting"):
        kept, labels = out[f"{f}_kept_labels"], t[f"{f}_labels"]
        assert ((kept != 0) == (labels == 1)).all()  # every positive is kept (1) or ignored (-1)


def test_criterion_ignores_hidden_positives():
    torch.manual_seed(1)
    outputs = {"pred_attn_logits": torch.randn(1, 2, 4), "pred_spatial_logits": torch.randn(1, 2, 6),
               "pred_contacting_logits": torch.randn(1, 2, 17)}
    t = target([[0], [1]], [[0, 2], [1]], [[3], [4]])
    spatial = t["spatial_labels"].clone()
    spatial[0, 2] = -1  # hide one of pair 0's two spatial positives
    kept = {**t, "attn_kept_labels": t["attn_labels"], "spatial_kept_labels": spatial,
            "contacting_kept_labels": t["contacting_labels"]}
    got = relation_losses([kept], outputs)["loss_spatial_ce"]

    cols = [0, 1, 3, 4, 5]  # pair 0 without the hidden column 2
    args = SimpleNamespace(num_attn_classes=3, num_spatial_classes=6, num_contacting_classes=17, alpha=0.5)
    crit = SetCriterionDSGG(37, 2, matcher=None, weight_dict={}, eos_coef=0.1, losses=[], args=args)
    probs = outputs["pred_spatial_logits"][0].sigmoid()
    a = crit._neg_loss(probs[0:1, cols], t["spatial_labels"][0:1, cols], alpha=0.5)  # 1 positive each, so the pooled loss is (a + b) / 2
    b = crit._neg_loss(probs[1:2], t["spatial_labels"][1:2], alpha=0.5)  # 1 positive each, so the pooled loss is (a + b) / 2
    assert torch.allclose(got, (a + b) / 2)
    negative = relation_losses([dict(kept, spatial_kept_labels=spatial.clamp(min=0))], outputs)
    assert not torch.allclose(got, negative["loss_spatial_ce"])
