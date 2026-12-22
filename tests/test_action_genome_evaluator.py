"""Tests for canonical ActionGenomeEvaluator (covering all v1 regression bugs)."""

import numpy as np
import pytest

from m3sgg2.evaluation.action_genome import (
    ActionGenomeEvaluator,
    DualConstraintActionGenomeEvaluator,
    FrameGroundTruth,
    FramePrediction,
)


def _make_single_pair_sample():
    # Person box [0,0,100,100] (class 1) and Chair box [50,50,150,150] (class 8)
    boxes = np.array([[0.0, 0.0, 100.0, 100.0], [50.0, 50.0, 150.0, 150.0]], dtype=np.float64)
    labels = np.array([1, 8], dtype=np.int64)
    # Triplets: (0->1, attn=0 looking_at), (1->0, spatial=3+2=5 in_front_of), (0->1, contact=9+5=14 holding)
    gt = FrameGroundTruth(
        boxes=boxes,
        labels=labels,
        triplets=np.array([[0, 1, 0], [1, 0, 5], [0, 1, 14]], dtype=np.int64),
    )

    attn_logits = np.array([[5.0, -2.0, -2.0]], dtype=np.float64)  # picks idx 0
    spat_probs = np.array([[0.05, 0.05, 0.95, 0.05, 0.05, 0.05]], dtype=np.float64)  # picks idx 2 -> global 5
    cont_probs = np.zeros((1, 17), dtype=np.float64)
    cont_probs[0, 5] = 0.92  # global 9+5=14

    pred = FramePrediction(
        boxes=boxes.copy(),
        labels=labels.copy(),
        scores=np.array([0.99, 0.95], dtype=np.float64),
        pair_idx=np.array([[0, 1]], dtype=np.int64),
        attention_scores=attn_logits,
        spatial_scores=spat_probs,
        contacting_scores=cont_probs,
        is_probabilities=False,
    )
    return gt, pred


def test_perfect_prediction_hits_100_recall():
    gt, pred = _make_single_pair_sample()
    ev = ActionGenomeEvaluator(mode="sgdet", constraint="with")
    frame_r = ev.evaluate_frame(gt, pred)
    assert frame_r[10] == pytest.approx(1.0)
    summary = ev.summarize()
    assert summary["R@10"] == pytest.approx(100.0)
    assert summary["R@20"] == pytest.approx(100.0)
    # 3 out of 26 predicates hit with 100% recall
    assert summary["mR@20"] == pytest.approx(3.0 / 26.0 * 100.0)


def test_reset_clears_mrecall_accumulators():
    """Regression test for m3sgg v1 bug where reset_result() leaked mR@K across epochs."""
    gt, pred = _make_single_pair_sample()
    ev = ActionGenomeEvaluator(mode="sgdet", constraint="with")
    ev.evaluate_frame(gt, pred)
    assert ev.summarize()["mR@20"] > 0.0

    ev.reset()
    # Evaluate a bad prediction (zero overlap boxes) after reset
    bad_pred = FramePrediction(
        boxes=np.array([[500.0, 500.0, 600.0, 600.0], [700.0, 700.0, 800.0, 800.0]]),
        labels=pred.labels,
        scores=pred.scores,
        pair_idx=pred.pair_idx,
        attention_scores=pred.attention_scores,
        spatial_scores=pred.spatial_scores,
        contacting_scores=pred.contacting_scores,
    )
    ev.evaluate_frame(gt, bad_pred)
    summary = ev.summarize()
    assert summary["R@20"] == pytest.approx(0.0)
    assert summary["mR@20"] == pytest.approx(0.0)


def test_evaluate_does_not_mutate_prediction_in_place():
    """Regression test for m3sgg v1 in-place softmax mutation bug."""
    gt, pred = _make_single_pair_sample()
    orig_attn = pred.attention_scores.copy()
    ev = ActionGenomeEvaluator(mode="predcls", constraint="with")
    ev.evaluate_frame(gt, pred)
    np.testing.assert_allclose(pred.attention_scores, orig_attn)


def test_probabilities_not_double_softmaxed_for_gmm_heads():
    """Regression test for TEMPURA GMM pre-normalized attention distributions."""
    gt, pred = _make_single_pair_sample()
    # Pre-normalized probabilities where class 0 has p=0.98
    gmm_pred = FramePrediction(
        boxes=pred.boxes,
        labels=pred.labels,
        scores=pred.scores,
        pair_idx=pred.pair_idx,
        attention_scores=np.array([[0.98, 0.01, 0.01]], dtype=np.float64),
        spatial_scores=pred.spatial_scores,
        contacting_scores=pred.contacting_scores,
        is_probabilities=True,
    )
    ev = ActionGenomeEvaluator(mode="predcls", constraint="with")
    _, _, scores = ev._build_ranked_triplets(gmm_pred)
    # Highest score should reflect 0.99 * 0.95 * 0.98 = 0.92169 (NOT softmax([0.98, 0.01, 0.01]) ~ 0.568!)
    assert np.max(scores) == pytest.approx(0.99 * 0.95 * 0.98, rel=1e-4)


def test_dual_constraint_evaluates_both_wc_and_nc():
    gt, pred = _make_single_pair_sample()
    dual = DualConstraintActionGenomeEvaluator(mode="sgdet")
    dual.evaluate_frame(gt, pred)
    res = dual.summarize()
    assert res["with_constraint"]["R@20"] == pytest.approx(100.0)
    assert res["no_constraint"]["R@20"] == pytest.approx(100.0)
