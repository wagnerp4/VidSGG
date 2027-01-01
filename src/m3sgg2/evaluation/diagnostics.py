"""Diagnostics beyond R@K / mR@K for Action Genome scene graphs.

- contradiction_rate: share of (person, object) pairs whose No-Constraint top-K triplets hold two
  predicates that cannot both be true (With Constraint keeps one predicate per family, so it can
  never show a contradiction; see CoupledSGA, arXiv 2611.06738).
- expected_calibration_error: reliability of predicate probabilities on pairs matched to GT.
- mean_recall_min_support: mR@K over predicates with at least `min_support` test labels, so a
  predicate seen once (twisting on AG200 test) cannot move mR by 1/26 on its own.

Predicate indices follow AG_ALL_PREDICATES (attention, spatial, contacting; 26 in total).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

from m3sgg2.datasets.action_genome_meta import AG_CONTACTING_PREDICATES, AG_PREDICATE_TO_IDX

_I = AG_PREDICATE_TO_IDX
CONTRADICTORY_PAIRS: tuple[tuple[int, int], ...] = (
    # attention is single-label in AG: any two of its three predicates exclude each other
    (_I["looking_at"], _I["not_looking_at"]),
    (_I["looking_at"], _I["unsure"]),
    (_I["not_looking_at"], _I["unsure"]),
    (_I["in_front_of"], _I["behind"]),
    (_I["above"], _I["beneath"]),
    # not_contacting excludes every contact; other_relationship is too vague to count
    *((_I["not_contacting"], _I[p]) for p in AG_CONTACTING_PREDICATES
      if p not in ("not_contacting", "other_relationship")),
)


def contradiction_rate(pair_scores: Iterable[np.ndarray], k: int = 20,
                       pairs: Sequence[tuple[int, int]] = CONTRADICTORY_PAIRS) -> tuple[float, int]:
    """pair_scores: per frame, [P, 26] No-Constraint triplet scores (pair confidence x predicate
    probability). Takes each frame's top-k triplets and returns (share of pairs with at least one
    triplet in the top-k that hold a contradictory predicate pair, number of such pairs)."""
    bad = total = 0
    a, b = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    for s in pair_scores:
        flat = np.argsort(-s, axis=None, kind="stable")[:k]
        chosen = np.zeros(s.shape, dtype=bool)
        chosen[np.unravel_index(flat, s.shape)] = True
        used = chosen.any(1)
        bad += int((chosen[:, a] & chosen[:, b]).any(1)[used].sum())
        total += int(used.sum())
    return (bad / total if total else 0.0), total


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Binary ECE over all entries: probs and labels (0/1) of the same shape, flattened."""
    p, y = np.asarray(probs, dtype=np.float64).ravel(), np.asarray(labels, dtype=np.float64).ravel()
    if p.size == 0:
        return 0.0
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for i in range(n_bins):
        m = bins == i
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(ece)


def mean_recall_min_support(class_recall: Sequence[float], support: Sequence[int],
                            min_support: int = 10) -> float:
    """Mean of class_recall over predicates whose test support is at least min_support."""
    r, n = np.asarray(class_recall, dtype=np.float64), np.asarray(support)
    keep = n >= min_support
    return float(r[keep].mean()) if keep.any() else 0.0


def suppress_contradictions(scores: np.ndarray, factor: float = 0.0,
                            pairs: Sequence[tuple[int, int]] = CONTRADICTORY_PAIRS) -> np.ndarray:
    """Greedy consistent decoding of [..., 26] predicate scores: visit predicates by descending
    score, keep one unless it contradicts a predicate already kept, multiply the rest by factor.
    The top predicate of each family always survives, so With-Constraint results are unchanged."""
    s = np.asarray(scores, dtype=np.float64)
    flat = s.reshape(-1, s.shape[-1])
    conflict = np.zeros((flat.shape[1],) * 2, dtype=bool)
    for a, b in pairs:
        conflict[a, b] = conflict[b, a] = True
    order = np.argsort(-flat, axis=1, kind="stable")
    kept = np.zeros(flat.shape, dtype=bool)
    rows = np.arange(len(flat))
    for j in range(flat.shape[1]):
        c = order[:, j]
        kept[rows, c] = ~(kept & conflict[c]).any(1)
    return np.where(kept, flat, flat * factor).reshape(s.shape)


def fit_temperature(logits: np.ndarray, labels: np.ndarray,
                    grid: Sequence[float] = tuple(np.round(np.arange(0.2, 5.01, 0.05), 2))) -> float:
    """Softmax temperature from grid minimising NLL; labels are class indices or one-hot rows."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels)
    y = y.argmax(-1) if y.ndim == z.ndim else y
    best, best_nll = 1.0, np.inf
    for t in grid:
        zt = z / t
        lse = np.log(np.exp(zt - zt.max(-1, keepdims=True)).sum(-1)) + zt.max(-1)
        nll = float(np.mean(lse - zt[np.arange(len(y)), y]))
        if nll < best_nll:
            best, best_nll = float(t), nll
    return best
