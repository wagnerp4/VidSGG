"""Loss helpers shared by the one-stage criteria."""

import torch
import torch.nn.functional as F


def safe_cross_entropy(
    logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = -100
) -> torch.Tensor:
    """F.cross_entropy that returns a graph-attached zero when no label counts.

    Upstream calls F.cross_entropy directly, which returns NaN when every label is missing or
    ignored: a batch whose frames all have no objects (e.g. after random cropping). Upstream
    training then stops on the non-finite loss.
    """
    if not (labels != ignore_index).any():
        return logits.sum() * 0.0
    return F.cross_entropy(logits, labels, ignore_index=ignore_index)
