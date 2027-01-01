"""Numerical parity: canonical ActionGenomeEvaluator vs the upstream RTAformer/OED evaluator.

The upstream BasicSceneGraphEvaluator is the TEMPURA-lineage protocol behind the published AG
tables. Both evaluators see the same frames (coco_ag targets + PostProcessDSGG outputs) and must
agree on every R@K and mR@K, with and without constraint.
"""

import contextlib
import io

import numpy as np
import pytest
import torch

from m3sgg2.evaluation.action_genome import ActionGenomeEvaluator, frame_from_coco_ag
from m3sgg2.models.one_stage.rtaformer.evaluate_recall import BasicSceneGraphEvaluator

KS = (10, 20, 50, 100)


def _logits_to_dist(rng, n, k, boost_idx=None, kind="softmax"):
    z = rng.normal(size=(n, k))
    if boost_idx is not None:
        for row, cols in boost_idx.items():
            z[row, cols] += 2.5
    if kind == "softmax":
        e = np.exp(z - z.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)
    return 1 / (1 + np.exp(-z))


def synthetic_frame(rng, num_objs: int, num_queries: int = 12):
    """One frame: a coco_ag target and a PostProcessDSGG-style prediction.

    The first `num_objs` queries sit near the GT pairs (most match at IoU 0.5, some do not) and
    lean towards the GT predicates; the rest are random, so recall lands between 0 and 1.
    """
    person = np.array([0.5, 0.5, 0.3, 0.6]) + rng.uniform(-0.05, 0.05, 4)
    objs = np.column_stack(
        [rng.uniform(0.2, 0.8, (num_objs, 2)), rng.uniform(0.1, 0.3, (num_objs, 2))]
    )
    obj_labels = rng.integers(2, 37, num_objs)
    attn_idx = rng.integers(0, 3, num_objs)
    spat = (rng.random((num_objs, 6)) < 0.3).astype(np.float32)
    cont = (rng.random((num_objs, 17)) < 0.15).astype(np.float32)
    target = {
        "boxes": torch.tensor(np.vstack([person, objs]), dtype=torch.float32),
        "labels": torch.tensor(np.concatenate([[1], obj_labels])),
        "obj_labels": torch.tensor(obj_labels),
        "attn_labels": torch.nn.functional.one_hot(torch.tensor(attn_idx), 3).float(),
        "spatial_labels": torch.tensor(spat),
        "contacting_labels": torch.tensor(cont),
    }

    q = num_queries
    jitter = rng.choice([0.01, 0.2], size=(q, 1), p=[0.8, 0.2])  # 0.2 usually breaks IoU >= 0.5
    sub = np.tile(person, (q, 1)) + rng.normal(0, 1, (q, 4)) * jitter
    obj = np.column_stack([rng.uniform(0.2, 0.8, (q, 2)), rng.uniform(0.1, 0.3, (q, 2))])
    obj[:num_objs] = objs + rng.normal(0, 1, (num_objs, 4)) * jitter[:num_objs]
    labels = rng.integers(2, 37, q)
    labels[:num_objs] = np.where(rng.random(num_objs) < 0.8, obj_labels, labels[:num_objs])
    near = range(num_objs)
    pred = {
        "pred_scores": np.concatenate([np.ones(q), rng.uniform(0.05, 1.0, q)]),
        "pred_labels": np.concatenate([np.ones(q), labels]),
        "pred_boxes": np.clip(np.vstack([sub, obj]), 0.01, 0.99),
        "pair_idx": np.column_stack([np.arange(q), np.arange(q, 2 * q)]),
        "attention_distribution": _logits_to_dist(rng, q, 3, {i: attn_idx[i] for i in near}),
        "spatial_distribution": _logits_to_dist(
            rng, q, 6, {i: np.flatnonzero(spat[i]) for i in near}, "sigmoid"
        ),
        "contacting_distribution": _logits_to_dist(
            rng, q, 17, {i: np.flatnonzero(cont[i]) for i in near}, "sigmoid"
        ),
    }
    return target, pred


def run_both(frames, constraint):
    upstream = BasicSceneGraphEvaluator(constraint=constraint)
    canonical = ActionGenomeEvaluator(mode="sgdet", constraint=constraint)
    for target, pred in frames:
        upstream.evaluate_scene_graph([target], [pred])
        canonical.evaluate_frame(*frame_from_coco_ag(target, pred))
    with contextlib.redirect_stdout(io.StringIO()):
        up = upstream.print_stats()
    return {k: 100.0 * float(v) for k, v in up.items()}, canonical.summarize()


@pytest.mark.parametrize("constraint", ["with", "no"])
def test_canonical_matches_upstream_on_synthetic_frames(constraint):
    rng = np.random.default_rng(0)
    frames = [synthetic_frame(rng, num_objs=int(rng.integers(1, 5))) for _ in range(200)]
    up, ours = run_both(frames, constraint)
    assert 5.0 < up["R@20"] < 95.0, "synthetic frames should give non-trivial recall"
    for k in KS:
        assert ours[f"R@{k}"] == pytest.approx(up[f"R@{k}"], abs=1e-9), f"R@{k}"
        assert ours[f"mR@{k}"] == pytest.approx(up[f"mR@{k}"], abs=1e-9), f"mR@{k}"


def test_mean_recall_averages_per_frame_class_recall():
    """TEMPURA protocol: per frame, recall of each predicate present; average over frames;
    then over all 26 predicates. Pooling hits/counts over frames gives a different number."""
    rng = np.random.default_rng(1)
    frames = [synthetic_frame(rng, num_objs=int(rng.integers(1, 5))) for _ in range(50)]
    ev = ActionGenomeEvaluator(mode="sgdet", constraint="with")
    per_class = [[] for _ in range(26)]
    for target, pred in frames:
        gt, p = frame_from_coco_ag(target, pred)
        ev.evaluate_frame(gt, p)
        single = ActionGenomeEvaluator(mode="sgdet", constraint="with")
        single.evaluate_frame(gt, p)
        present = np.unique(gt.triplets[:, 2])
        recalls = single.per_predicate_recall(k=20)
        for c in present:
            per_class[c].append(list(recalls.values())[c] / 100.0)
    expected = 100.0 * sum(np.mean(v) if v else 0.0 for v in per_class) / 26
    assert ev.summarize()["mR@20"] == pytest.approx(expected, abs=1e-9)
