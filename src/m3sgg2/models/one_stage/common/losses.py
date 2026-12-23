"""Loss helpers shared by the one-stage criteria."""

import torch
import torch.nn.functional as F


def attn_cross_entropy(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Cross-entropy over matched pairs that stays finite when there are none.

    Upstream calls F.cross_entropy directly, which returns NaN for zero matched pairs (a batch
    whose frames all have no objects, e.g. after random cropping) and stops training.
    """
    if labels.numel() == 0:
        return logits.sum() * 0.0  # zero, but still attached to the graph
    return F.cross_entropy(logits, labels)
