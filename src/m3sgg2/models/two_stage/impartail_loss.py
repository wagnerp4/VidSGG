"""ImparTail curriculum loss-masking debiaser (Peddi et al., CVPR 2025 Highlight).

Reference: arXiv:2411.13059 (https://github.com/rohithpeddi/ImparTail).
Plug-and-play wrapper compatible with both two-stage (STTran / DSG-DETR)
and one-stage (OED / RTAformer) predicate classification heads with zero
inference-time overhead.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ImparTailCurriculumLoss(nn.Module):
    """Curriculum head-class loss masking for unbiased VidSGG.

    Progressively reduces the fraction of head-predicate samples contributing to
    the gradient from `max_keep_ratio` down to `min_keep_ratio` (e.g. 0.10) across
    training epochs while always retaining 100% of tail-predicate samples.
    """

    def __init__(
        self,
        class_counts: torch.Tensor,
        total_epochs: int,
        min_keep_ratio: float = 0.1,
        max_keep_ratio: float = 1.0,
        warmup_epochs: int = 1,
        head_quantile: float = 0.5,
    ) -> None:
        super().__init__()
        if not (0.0 < min_keep_ratio <= max_keep_ratio <= 1.0):
            raise ValueError("Keep ratios must satisfy 0 < min_keep_ratio <= max_keep_ratio <= 1")
        self.total_epochs = max(1, int(total_epochs))
        self.min_keep_ratio = float(min_keep_ratio)
        self.max_keep_ratio = float(max_keep_ratio)
        self.warmup_epochs = max(0, int(warmup_epochs))

        counts = class_counts.float().clamp(min=1.0)
        threshold = torch.quantile(counts, head_quantile)
        is_head = counts >= threshold
        self.register_buffer("class_counts", counts)
        self.register_buffer("is_head_class", is_head)

    def keep_ratio_for_epoch(self, epoch: int) -> float:
        """Compute current head-class retention probability for `epoch` (0-indexed)."""
        if epoch < self.warmup_epochs:
            return self.max_keep_ratio
        denom = max(1, self.total_epochs - 1 - self.warmup_epochs)
        progress = min(1.0, max(0.0, (epoch - self.warmup_epochs) / denom))
        return self.max_keep_ratio - progress * (self.max_keep_ratio - self.min_keep_ratio)

    def sample_mask(
        self,
        targets: torch.Tensor,
        epoch: int,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Return a float mask in {0.0, 1.0} matching `targets` shape.

        Supports either:
        - 1D single-label class indices `[N]` (e.g. attention predicates)
        - 2D multi-hot targets `[N, C]` (e.g. spatial / contacting predicates)
        """
        keep_p = self.keep_ratio_for_epoch(epoch)
        device = targets.device

        if targets.dim() == 1:
            is_head = self.is_head_class.to(device)[targets.long()]
            rand = torch.rand(targets.shape, device=device, generator=generator)
            keep = (~is_head) | (rand < keep_p)
            return keep.float()

        if targets.dim() == 2:
            # A sample is treated as head-only if all its active positive labels are head classes
            pos = targets > 0.5
            head_flags = self.is_head_class.to(device).unsqueeze(0)
            has_tail = (pos & (~head_flags)).any(dim=1)
            has_any = pos.any(dim=1)
            is_head_only = has_any & (~has_tail)
            rand = torch.rand((targets.shape[0],), device=device, generator=generator)
            keep = (~is_head_only) | (rand < keep_p)
            return keep.float().unsqueeze(1).expand_as(targets)

        raise ValueError(f"Expected 1D or 2D targets, got shape {tuple(targets.shape)}")

    def forward(
        self,
        per_sample_loss: torch.Tensor,
        targets: torch.Tensor,
        epoch: int,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Apply curriculum mask to unreduced (`reduction='none'`) loss tensor."""
        mask = self.sample_mask(targets, epoch=epoch, generator=generator).to(per_sample_loss.dtype)
        denom = mask.sum().clamp(min=1.0)
        return (per_sample_loss * mask).sum() / denom
