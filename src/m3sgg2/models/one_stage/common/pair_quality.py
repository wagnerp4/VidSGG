"""Pair-quality head for one-stage VidSGG models: re-rank (person, object) query pairs.

The With- and No-Constraint evaluators rank triplets by pair confidence x predicate score, and
RTAformer's pair confidence is the object-class probability alone, so duplicate queries and
badly localised pairs compete with the real ones. A small MLP on the final instance and relation
query states predicts pair quality; at test time the object score is multiplied by quality^alpha.

Targets per query, from the model's own Hungarian matching:
- "binary": 1 for matched queries, 0 otherwise (a pair-relevance head)
- "iou":    min(IoU_sub, IoU_obj) for matched queries, 0 otherwise (IoU-aware quality)
- "iou_cls": "iou" times 1[predicted object class == GT class]
- "any":    one-to-many, for every query: max over GT pairs of min(IoU_sub, IoU_obj) x class match.
            Recall@K does not penalise duplicates of a correct pair, so they are positives here.
"""

from __future__ import annotations

import torch
from torch import nn

from m3sgg2.models.one_stage.common.box_ops import box_cxcywh_to_xyxy, box_iou

TARGETS = ("binary", "iou", "iou_cls", "any")


class PairQualityHead(nn.Module):
    def __init__(self, d_model: int = 256, hidden: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(nn.LayerNorm(2 * d_model), nn.Linear(2 * d_model, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, ins_hidden: torch.Tensor, rel_hidden: torch.Tensor) -> torch.Tensor:
        """[B, Q, d] x 2 -> quality logits [B, Q]."""
        return self.mlp(torch.cat([ins_hidden, rel_hidden], -1).float()).squeeze(-1)


def quality_targets(outputs: dict, targets: list[dict], indices, mode: str = "iou") -> torch.Tensor:
    """[B, Q] quality targets for one batch; indices from the matcher, (query_idx, gt_idx) per frame."""
    if mode not in TARGETS:
        raise ValueError(f"mode must be one of {TARGETS}")
    sub, obj = outputs["pred_sub_boxes"], outputs["pred_obj_boxes"]
    out = torch.zeros(sub.shape[:2], device=sub.device)
    if mode == "any":
        for b, t in enumerate(targets):
            if len(t["obj_labels"]) == 0:
                continue
            iou_s = box_iou(box_cxcywh_to_xyxy(sub[b]), box_cxcywh_to_xyxy(t["sub_boxes"]))[0]
            iou_o = box_iou(box_cxcywh_to_xyxy(obj[b]), box_cxcywh_to_xyxy(t["obj_boxes"]))[0]
            same = outputs["pred_obj_logits"][b, :, :-1].argmax(-1)[:, None] == t["obj_labels"][None]
            out[b] = (torch.minimum(iou_s, iou_o) * same).max(1).values.detach().float()
        return out
    for b, (qi, gi) in enumerate(indices):
        if len(qi) == 0:
            continue
        if mode == "binary":
            out[b, qi] = 1.0
            continue
        t = targets[b]
        iou_s = box_iou(box_cxcywh_to_xyxy(sub[b, qi]), box_cxcywh_to_xyxy(t["sub_boxes"][gi]))[0].diagonal()
        iou_o = box_iou(box_cxcywh_to_xyxy(obj[b, qi]), box_cxcywh_to_xyxy(t["obj_boxes"][gi]))[0].diagonal()
        q = torch.minimum(iou_s, iou_o)
        if mode == "iou_cls":
            q = q * (outputs["pred_obj_logits"][b, qi, :-1].argmax(-1) == t["obj_labels"][gi]).float()
        out[b, qi] = q.detach().float()
    return out
