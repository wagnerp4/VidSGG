"""Residual predicate refiner for one-stage VidSGG models, trained on top of a frozen checkpoint.

An MLP reads the final instance and relation query states, the pair's box geometry and optional
extra per-query cues (for example depth inside each box) and adds residual logits to the
attention, spatial and contacting heads. Its last layer starts at zero, so an untrained refiner
reproduces the checkpoint exactly.
"""

from __future__ import annotations

import torch
from torch import nn

HEADS = (("pred_attn_logits", 4), ("pred_spatial_logits", 6), ("pred_contacting_logits", 17))
NUM_GEOMETRY = 10


def box_geometry(sub: torch.Tensor, obj: torch.Tensor) -> torch.Tensor:
    """[..., 4] cxcywh boxes (normalised) -> [..., 10]: object offset in subject units, log size
    ratios, IoU, intersection over object area, both box centres' y and the object's area."""
    eps = 1e-4
    sw, sh = sub[..., 2].clamp(min=eps), sub[..., 3].clamp(min=eps)
    ow, oh = obj[..., 2].clamp(min=eps), obj[..., 3].clamp(min=eps)
    dx, dy = (obj[..., 0] - sub[..., 0]) / sw, (obj[..., 1] - sub[..., 1]) / sh
    lo = torch.maximum(sub[..., :2] - sub[..., 2:] / 2, obj[..., :2] - obj[..., 2:] / 2)
    hi = torch.minimum(sub[..., :2] + sub[..., 2:] / 2, obj[..., :2] + obj[..., 2:] / 2)
    inter = (hi - lo).clamp(min=0).prod(-1)
    union = sw * sh + ow * oh - inter
    return torch.stack([dx.clamp(-10, 10), dy.clamp(-10, 10), torch.log(ow / sw), torch.log(oh / sh),
                        inter / union, inter / (ow * oh), sub[..., 1], obj[..., 1], ow * oh,
                        (obj[..., 1] + oh / 2) - (sub[..., 1] + sh / 2)], -1)


class PredicateRefiner(nn.Module):
    def __init__(self, d_model: int = 256, num_extra: int = 0, hidden: int = 256, use_states: bool = True):
        super().__init__()
        self.use_states, self.num_extra = use_states, num_extra
        d_in = (2 * d_model if use_states else 0) + NUM_GEOMETRY + num_extra
        out = sum(n for _, n in HEADS)
        self.mlp = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, out))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, outputs: dict, extra: torch.Tensor | None = None) -> dict:
        """outputs: the model's head outputs plus ins_hidden / rel_hidden. Returns a copy with the
        three predicate logits replaced by base + residual."""
        parts = [box_geometry(outputs["pred_sub_boxes"], outputs["pred_obj_boxes"]).float()]
        if self.use_states:
            parts = [outputs["ins_hidden"].float(), outputs["rel_hidden"].float(), *parts]
        if self.num_extra:
            parts.append(extra.float())
        delta = self.mlp(torch.cat(parts, -1)).split([n for _, n in HEADS], -1)
        refined = dict(outputs)
        for (key, _), d in zip(HEADS, delta):
            refined[key] = outputs[key].float() + d
        return refined


NUM_DEPTH = 8


def box_depth_features(depth: torch.Tensor, sub: torch.Tensor, obj: torch.Tensor, grid: int = 5) -> torch.Tensor:
    """depth [B, H, W] relative disparity (larger = closer), boxes [B, Q, 4] normalised cxcywh ->
    [B, Q, 8]: mean / min / max disparity on a grid x grid sample inside the subject and the
    object box, the object-minus-subject mean and their log ratio."""
    t = (torch.arange(grid, device=depth.device, dtype=torch.float32) + 0.5) / grid - 0.5
    gy, gx = torch.meshgrid(t, t, indexing="ij")
    feats = []
    for box in (sub, obj):
        x = box[..., 0, None] + gx.flatten() * box[..., 2, None]  # [B, Q, grid^2]
        y = box[..., 1, None] + gy.flatten() * box[..., 3, None]
        pts = torch.stack([x, y], -1) * 2 - 1  # grid_sample wants [-1, 1]
        v = torch.nn.functional.grid_sample(depth[:, None].float(), pts.float(), align_corners=False)[:, 0]
        feats.append(torch.stack([v.mean(-1), v.min(-1).values, v.max(-1).values], -1))
    s, o = feats
    rel = torch.stack([o[..., 0] - s[..., 0],
                       torch.log(o[..., 0].clamp(min=1e-3) / s[..., 0].clamp(min=1e-3))], -1)
    return torch.cat([s, o, rel], -1)
