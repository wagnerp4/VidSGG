"""Post-hoc predicate prior correction (logit adjustment) for Action Genome predicate heads.

Per family (attention, spatial, contacting), shift each class logit by its training prior:

    z_c - tau * clip(log pi_c - mean_c log pi_c, -bound, bound)

pi is the family prior (n_c / sum n), or the prior given the object class o, smoothed towards
the family prior:  pi(c | o) = (n_oc + lam * pi_c) / (n_o + lam),  n_o = sum_c n_oc.
Centring keeps the softmax unchanged and the family's mean sigmoid level where it was; the
bound keeps one rare class from taking over (PumpKin-style bounded corrections).

frequency() gives the frequency baseline: the predicate distribution of the object class,
which tells how much the predicate head adds over "this object usually has these relations".
"""

from __future__ import annotations

import numpy as np

FAMILIES = ("attn", "spatial", "contacting")


class PredicatePrior:
    def __init__(self, counts: dict[str, np.ndarray], pairs: np.ndarray) -> None:
        """counts[f]: [num_obj_classes, C] label counts per object class; pairs: [num_obj_classes]."""
        self.counts = {f: np.asarray(counts[f], dtype=np.float64) for f in FAMILIES}
        self.pairs = np.asarray(pairs, dtype=np.float64)

    @classmethod
    def from_targets(cls, targets, num_obj_classes: int = 37) -> PredicatePrior:
        counts = {f: None for f in FAMILIES}
        pairs = np.zeros(num_obj_classes)
        for t in targets:
            obj = np.asarray(t["obj_labels"], dtype=np.int64)
            np.add.at(pairs, obj, 1)
            for f in FAMILIES:
                lab = np.asarray(t[f"{f}_labels"], dtype=np.float64)
                if counts[f] is None:
                    counts[f] = np.zeros((num_obj_classes, lab.shape[1]))
                np.add.at(counts[f], obj, lab)
        return cls(counts, pairs)

    def family_prior(self, f: str) -> np.ndarray:
        n = self.counts[f].sum(0) + 1.0
        return n / n.sum()

    def log_prior(self, f: str, lam: float | None = None) -> np.ndarray:
        """Centred log prior: [C] for the family prior (lam None), else [num_obj_classes, C]."""
        pi = self.family_prior(f)
        if lam is not None:
            n = self.counts[f]
            pi = (n + lam * pi) / (n.sum(1, keepdims=True) + lam)
        lp = np.log(pi)
        return lp - lp.mean(-1, keepdims=True)

    def adjust(self, logits: dict[str, np.ndarray], obj_cls: np.ndarray, tau: float,
               lam: float | None = None, bound: float | None = None) -> dict[str, np.ndarray]:
        """Logits [..., C] per family; obj_cls [...] object class of each pair (used if lam)."""
        out = {}
        for f in FAMILIES:
            lp = self.log_prior(f, lam)
            shift = lp[obj_cls] if lam is not None else lp
            if bound is not None:
                shift = np.clip(shift, -bound, bound)
            out[f] = logits[f] - tau * shift
        return out

    def frequency(self, f: str, obj_cls: np.ndarray) -> np.ndarray:
        """P(label c | object class) per pair; objects never seen in training get the family rate."""
        rate = self.counts[f] / np.maximum(self.pairs[:, None], 1.0)
        family = self.counts[f].sum(0) / max(self.pairs.sum(), 1.0)
        rate[self.pairs == 0] = family
        return rate[obj_cls]
