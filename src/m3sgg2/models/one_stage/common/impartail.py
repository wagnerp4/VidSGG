"""ImparTail partial-annotation curriculum for one-stage (DETR-style) predicate heads.

Upstream ImparTail (third_party/ImparTail, PartialAG with maintain_distribution=False)
keeps a budget of ratio * N annotations per predicate family (attention, spatial,
contacting), split evenly over the family's C classes. Head classes lose most of their
labels and tail classes keep all of theirs. The curriculum is 40% in epoch 0 and 10% after.

This sampler draws the same thing per annotation. Class c, with n_c annotations, is kept
with probability min(1, ratio * N / (C * n_c)), the expected value of upstream's uniform
multinomial split. Two differences from upstream: masks are redrawn every step, where
upstream fixes one mask per ratio, and the matcher still sees the full labels.

The criterion reads ``{family}_kept_labels``. A pair with no kept label is dropped from
that family's loss. In multi-label families a dropped positive turns into a negative,
as in upstream's _prepare_labels_and_distribution.
"""

from __future__ import annotations

import torch

FAMILIES = ("attn", "spatial", "contacting")


def curriculum_ratio(epoch: int) -> float:
    """Upstream init_curriculum_dataset: 40% partial annotations in epoch 0, then 10%."""
    return 0.4 if epoch == 0 else 0.1


class PartialAnnotationSampler:
    def __init__(self, counts: dict[str, torch.Tensor]) -> None:
        self.counts = {f: counts[f].double() for f in FAMILIES}

    @classmethod
    def from_targets(cls, targets) -> PartialAnnotationSampler:
        return cls({f: sum(t[f"{f}_labels"].sum(0) for t in targets) for f in FAMILIES})

    def keep_probs(self, ratio: float) -> dict[str, torch.Tensor]:
        probs = {}
        for f, n in self.counts.items():
            per_class_budget = ratio * n.sum() / len(n)
            probs[f] = (per_class_budget / n.clamp(min=1)).clamp(max=1.0).float()
        return probs

    def sample(self, target: dict, ratio: float, generator: torch.Generator | None = None) -> dict:
        """A copy of ``target`` with ``{family}_kept_labels``: the labels, minus dropped positives."""
        out = dict(target)
        for f, p in self.keep_probs(ratio).items():
            labels = target[f"{f}_labels"]
            draw = torch.rand(labels.shape, generator=generator) < p
            out[f"{f}_kept_labels"] = labels * draw.to(labels.device, labels.dtype)
        return out
