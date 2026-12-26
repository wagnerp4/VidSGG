from types import SimpleNamespace

import torch

from m3sgg2.models.one_stage.rtaformer.dsgg_multi_sgdet import SetCriterionDSGG


def _criterion(rate, mode):
    args = SimpleNamespace(num_attn_classes=3, num_spatial_classes=6, num_contacting_classes=17, alpha=0.5)
    crit = SetCriterionDSGG(37, 2, matcher=None, weight_dict={}, eos_coef=0.1, losses=[], args=args)
    crit.llr_rate, crit.llr_mode = rate, mode
    return crit


def test_large_loss_targets_pick_most_confident_negatives():
    probs = torch.tensor([[0.9, 0.8, 0.1, 0.2], [0.7, 0.05, 0.3, 0.6]])
    gt = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, -1.0]])  # 5 negatives, one ignored entry
    out = _criterion(0.4, "reject")._large_loss_targets(probs, gt)  # int(0.4 * 5) = 2: 0.8 and 0.7
    assert out.tolist() == [[1.0, -1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, -1.0]]
    out = _criterion(0.4, "correct")._large_loss_targets(probs, gt)
    assert out.tolist() == [[1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, -1.0]]
    assert gt[0, 1] == 0.0  # input untouched
    assert _criterion(0.1, "reject")._large_loss_targets(probs, gt) is gt  # k = 0
