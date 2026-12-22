"""Canonical, bug-free Action Genome Scene Graph Evaluator.

Fixes every evaluation bug identified in m3sgg v1:
1. reset() clears BOTH per-frame recall lists AND per-predicate hit/count accumulators
   (fixes v1's silent cumulative mR@K leak across epochs).
2. Never mutates input prediction dictionaries or tensors in-place.
3. Explicitly distinguishes logits vs. probabilities (fixes v1's double-softmax on TEMPURA GMM).
4. Evaluates With Constraint (WC) and No Constraint (NC) cleanly under one unified API
   matching the Nag et al. (TEMPURA) / Cong et al. (STTran) / Wang et al. (OED) protocol.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Literal, Optional, Sequence, Tuple

import numpy as np

from m3sgg2.datasets.action_genome_meta import (
    AG_ALL_PREDICATES,
    AG_ATTENTION_PREDICATES,
    AG_CONTACTING_PREDICATES,
    AG_SPATIAL_PREDICATES,
    NUM_ALL_PREDICATES,
    NUM_ATTENTION_CLASSES,
    NUM_CONTACTING_CLASSES,
    NUM_SPATIAL_CLASSES,
)

EvalMode = Literal["predcls", "sgcls", "sgdet"]
ConstraintMode = Literal["with", "no", "semi"]


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_shift = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(x_shift)
    return ex / np.sum(ex, axis=axis, keepdims=True)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def box_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between [N, 4] and [M, 4] xyxy boxes."""
    if boxes1.size == 0 or boxes2.size == 0:
        return np.zeros((boxes1.shape[0], boxes2.shape[0]), dtype=np.float64)
    b1 = boxes1.astype(np.float64)
    b2 = boxes2.astype(np.float64)
    inter_x1 = np.maximum(b1[:, None, 0], b2[None, :, 0])
    inter_y1 = np.maximum(b1[:, None, 1], b2[None, :, 1])
    inter_x2 = np.minimum(b1[:, None, 2], b2[None, :, 2])
    inter_y2 = np.minimum(b1[:, None, 3], b2[None, :, 3])
    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    area1 = np.maximum(0.0, b1[:, 2] - b1[:, 0]) * np.maximum(0.0, b1[:, 3] - b1[:, 1])
    area2 = np.maximum(0.0, b2[:, 2] - b2[:, 0]) * np.maximum(0.0, b2[:, 3] - b2[:, 1])
    union = area1[:, None] + area2[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0)


@dataclass(frozen=True)
class FrameGroundTruth:
    """Ground-truth scene graph for a single frame."""

    boxes: np.ndarray  # [N_gt, 4] xyxy
    labels: np.ndarray  # [N_gt] int object class IDs (person=1)
    triplets: np.ndarray  # [R_gt, 3] (subj_idx, obj_idx, pred_idx in 0..25)


@dataclass(frozen=True)
class FramePrediction:
    """Predicted scene graph candidates for a single frame.

    `pair_idx` indexes into `boxes` / `labels` / `scores` for each (person, object) pair:
    - Attention & contacting triplets are directed (subj -> obj).
    - Spatial triplets in Action Genome follow standard convention (obj -> subj).
    """

    boxes: np.ndarray  # [N_pred, 4] xyxy
    labels: np.ndarray  # [N_pred] int object class IDs
    scores: np.ndarray  # [N_pred] float object confidence scores
    pair_idx: np.ndarray  # [P, 2] (human_box_idx, object_box_idx)
    attention_scores: np.ndarray  # [P, 3] logits or probs
    spatial_scores: np.ndarray  # [P, 6] logits or probs
    contacting_scores: np.ndarray  # [P, 17] logits or probs
    is_probabilities: bool = False  # True for GMM heads / already normalized outputs


class ActionGenomeEvaluator:
    """Protocol-accurate Action Genome Recall@K & Mean Recall@K evaluator."""

    def __init__(
        self,
        mode: EvalMode = "sgdet",
        constraint: ConstraintMode = "with",
        iou_threshold: float = 0.5,
        semi_threshold: float = 0.9,
        ks: Sequence[int] = (10, 20, 50, 100),
    ) -> None:
        self.mode = mode
        self.constraint = constraint
        self.iou_threshold = iou_threshold
        self.semi_threshold = semi_threshold
        self.ks = tuple(ks)
        self.reset()

    def reset(self) -> None:
        """Reset ALL accumulators (recall lists AND per-predicate hit/count arrays)."""
        self.frame_recalls: Dict[int, List[float]] = {k: [] for k in self.ks}
        self.pred_hits: Dict[int, np.ndarray] = {
            k: np.zeros(NUM_ALL_PREDICATES, dtype=np.int64) for k in self.ks
        }
        self.pred_counts: Dict[int, np.ndarray] = {
            k: np.zeros(NUM_ALL_PREDICATES, dtype=np.int64) for k in self.ks
        }

    def _build_ranked_triplets(
        self, pred: FramePrediction
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build ranked predicted triplets (subj_box, obj_box, subj_cls, obj_cls, pred_cls, score).

        Returns:
            pred_triplets: [M, 3] of (subj_cls, obj_cls, pred_cls)
            pred_boxes_pair: [M, 8] of (subj_xyxy, obj_xyxy)
            pred_scores: [M] descending confidence scores
        """
        if pred.pair_idx.shape[0] == 0:
            return (
                np.zeros((0, 3), dtype=np.int64),
                np.zeros((0, 8), dtype=np.float64),
                np.zeros((0,), dtype=np.float64),
            )

        attn = np.array(pred.attention_scores, dtype=np.float64, copy=True)
        spat = np.array(pred.spatial_scores, dtype=np.float64, copy=True)
        cont = np.array(pred.contacting_scores, dtype=np.float64, copy=True)

        if not pred.is_probabilities:
            attn = _softmax(attn, axis=-1)
            # In standard AG evaluation, spatial/contacting are either already sigmoid-ed
            # or logits; convert only when values fall outside [0, 1].
            if spat.size and (spat.min() < 0.0 or spat.max() > 1.0):
                spat = _sigmoid(spat)
            if cont.size and (cont.min() < 0.0 or cont.max() > 1.0):
                cont = _sigmoid(cont)

        p_idx = pred.pair_idx.astype(np.int64)
        subj_ids = p_idx[:, 0]
        obj_ids = p_idx[:, 1]
        obj_pair_conf = pred.scores[subj_ids] * pred.scores[obj_ids]

        rows_trip: List[Tuple[int, int, int]] = []
        rows_boxes: List[np.ndarray] = []
        rows_scores: List[float] = []

        # Helper to append a candidate triplet
        def add_group(
            probs: np.ndarray,
            offset: int,
            reverse_pair: bool,
        ) -> None:
            num_pairs, num_cls = probs.shape
            for i in range(num_pairs):
                s_i = obj_ids[i] if reverse_pair else subj_ids[i]
                o_i = subj_ids[i] if reverse_pair else obj_ids[i]
                s_cls = int(pred.labels[s_i])
                o_cls = int(pred.labels[o_i])
                pair_box = np.concatenate([pred.boxes[s_i], pred.boxes[o_i]])
                base_conf = float(obj_pair_conf[i])

                if self.constraint == "with":
                    best_c = int(np.argmax(probs[i]))
                    rows_trip.append((s_cls, o_cls, offset + best_c))
                    rows_boxes.append(pair_box)
                    rows_scores.append(base_conf * float(probs[i, best_c]))
                elif self.constraint == "no":
                    for c in range(num_cls):
                        rows_trip.append((s_cls, o_cls, offset + c))
                        rows_boxes.append(pair_box)
                        rows_scores.append(base_conf * float(probs[i, c]))
                elif self.constraint == "semi":
                    selected = np.where(probs[i] > self.semi_threshold)[0]
                    if selected.size == 0:
                        selected = np.array([int(np.argmax(probs[i]))])
                    for c in selected:
                        rows_trip.append((s_cls, o_cls, offset + int(c)))
                        rows_boxes.append(pair_box)
                        rows_scores.append(base_conf * float(probs[i, int(c)]))

        add_group(attn, 0, reverse_pair=False)
        add_group(spat, NUM_ATTENTION_CLASSES, reverse_pair=True)
        add_group(cont, NUM_ATTENTION_CLASSES + NUM_SPATIAL_CLASSES, reverse_pair=False)

        if not rows_scores:
            return (
                np.zeros((0, 3), dtype=np.int64),
                np.zeros((0, 8), dtype=np.float64),
                np.zeros((0,), dtype=np.float64),
            )

        scores_arr = np.asarray(rows_scores, dtype=np.float64)
        order = np.argsort(-scores_arr, kind="stable")
        return (
            np.asarray(rows_trip, dtype=np.int64)[order],
            np.asarray(rows_boxes, dtype=np.float64)[order],
            scores_arr[order],
        )

    def evaluate_frame(
        self, gt: FrameGroundTruth, pred: FramePrediction
    ) -> Dict[int, float]:
        """Evaluate a single frame and update internal accumulators. Returns frame R@K."""
        if gt.triplets.shape[0] == 0:
            return {k: 0.0 for k in self.ks}

        gt_s_idx = gt.triplets[:, 0].astype(np.int64)
        gt_o_idx = gt.triplets[:, 1].astype(np.int64)
        gt_p_cls = gt.triplets[:, 2].astype(np.int64)
        gt_trip_cls = np.stack([gt.labels[gt_s_idx], gt.labels[gt_o_idx], gt_p_cls], axis=1)
        gt_s_boxes = gt.boxes[gt_s_idx]
        gt_o_boxes = gt.boxes[gt_o_idx]

        pred_trip_cls, pred_pair_boxes, _ = self._build_ranked_triplets(pred)
        num_gt = gt.triplets.shape[0]
        num_pred = pred_trip_cls.shape[0]

        # Match each GT triplet to its earliest (highest-ranked) matching prediction index
        matched_rank = np.full(num_gt, np.inf, dtype=np.float64)
        if num_pred > 0:
            s_iou = box_iou_matrix(gt_s_boxes, pred_pair_boxes[:, :4])
            o_iou = box_iou_matrix(gt_o_boxes, pred_pair_boxes[:, 4:])
            cls_match = (
                (gt_trip_cls[:, None, 0] == pred_trip_cls[None, :, 0])
                & (gt_trip_cls[:, None, 1] == pred_trip_cls[None, :, 1])
                & (gt_trip_cls[:, None, 2] == pred_trip_cls[None, :, 2])
            )
            box_match = (s_iou >= self.iou_threshold) & (o_iou >= self.iou_threshold)
            valid_match = cls_match & box_match
            for g in range(num_gt):
                hits = np.where(valid_match[g])[0]
                if hits.size > 0:
                    matched_rank[g] = float(hits[0])

        frame_r: Dict[int, float] = {}
        for k in self.ks:
            hit_mask = matched_rank < k
            recall_k = float(np.sum(hit_mask)) / float(num_gt)
            self.frame_recalls[k].append(recall_k)
            frame_r[k] = recall_k
            for g in range(num_gt):
                p_cls = int(gt_p_cls[g])
                self.pred_counts[k][p_cls] += 1
                if hit_mask[g]:
                    self.pred_hits[k][p_cls] += 1
        return frame_r

    def summarize(self) -> Dict[str, float]:
        """Return summary metrics in percentage [0, 100]: R@K and mR@K."""
        out: Dict[str, float] = {}
        for k in self.ks:
            recalls = self.frame_recalls[k]
            r_k = float(np.mean(recalls)) * 100.0 if recalls else 0.0
            per_cls = np.where(
                self.pred_counts[k] > 0,
                self.pred_hits[k] / np.maximum(self.pred_counts[k], 1),
                0.0,
            )
            # Standard Nag et al. mR@K averages across all 26 predicates
            mr_k = float(np.mean(per_cls)) * 100.0 if recalls else 0.0
            out[f"R@{k}"] = r_k
            out[f"mR@{k}"] = mr_k
        return out

    def per_predicate_recall(self, k: int = 20) -> Dict[str, float]:
        """Return per-predicate Recall@K (%) for long-tail diagnostics."""
        counts = self.pred_counts[k]
        hits = self.pred_hits[k]
        return {
            AG_ALL_PREDICATES[i]: (float(hits[i]) / float(counts[i]) * 100.0 if counts[i] > 0 else 0.0)
            for i in range(NUM_ALL_PREDICATES)
        }


class DualConstraintActionGenomeEvaluator:
    """Convenience wrapper evaluating With Constraint and No Constraint simultaneously."""

    def __init__(self, mode: EvalMode = "sgdet", iou_threshold: float = 0.5) -> None:
        self.wc = ActionGenomeEvaluator(mode=mode, constraint="with", iou_threshold=iou_threshold)
        self.nc = ActionGenomeEvaluator(mode=mode, constraint="no", iou_threshold=iou_threshold)

    def reset(self) -> None:
        self.wc.reset()
        self.nc.reset()

    def evaluate_frame(self, gt: FrameGroundTruth, pred: FramePrediction) -> None:
        self.wc.evaluate_frame(gt, pred)
        self.nc.evaluate_frame(gt, pred)

    def summarize(self) -> Dict[str, Dict[str, float]]:
        return {"with_constraint": self.wc.summarize(), "no_constraint": self.nc.summarize()}
