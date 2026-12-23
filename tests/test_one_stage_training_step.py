"""Training-step tests: forward -> criterion -> backward -> optimizer.step on synthetic AG targets.

Each test checks that the weighted loss is finite, that every trainable parameter moves after one
AdamW step, and that frozen parameters (DINOv2, the frozen spatial stage) stay bit-identical.
"""

import pytest
import torch

from m3sgg2.models.one_stage import build_one_stage_model
from m3sgg2.models.one_stage.common.misc import NestedTensor

RTA_IMG = 518  # timm DINOv2 has a fixed 518x518 patch grid
TINY_RTA = {
    "backbone": "vit_small_patch14_dinov2",
    "pretrained_backbone": False,
    "enc_layers": 1,
    "dec_layers_hopd": 2,
    "dec_layers_interaction": 2,
    "num_queries": 8,
    "device": "cpu",
}


def ag_target(num_objs: int = 2, seed: int = 0) -> dict:
    """One Action Genome frame in the coco_ag target format: a person plus `num_objs` objects."""
    g = torch.Generator().manual_seed(seed)
    centers = torch.rand(num_objs, 2, generator=g) * 0.5 + 0.25
    sizes = torch.rand(num_objs, 2, generator=g) * 0.2 + 0.1
    obj_boxes = torch.cat([centers, sizes], dim=1)
    person = torch.tensor([[0.5, 0.5, 0.4, 0.8]])
    obj_labels = torch.randint(2, 37, (num_objs,), generator=g)
    attn = torch.nn.functional.one_hot(torch.randint(0, 3, (num_objs,), generator=g), 3).float()
    return {
        "labels": torch.cat([torch.tensor([1]), obj_labels]),
        "boxes": torch.cat([person, obj_boxes]),
        "obj_labels": obj_labels,
        "sub_labels": torch.ones(num_objs, dtype=torch.int64),
        "sub_boxes": person.repeat(num_objs, 1),
        "obj_boxes": obj_boxes,
        "attn_labels": attn,
        "spatial_labels": (torch.rand(num_objs, 6, generator=g) > 0.7).float(),
        "contacting_labels": (torch.rand(num_objs, 17, generator=g) > 0.8).float(),
        "matching_labels": torch.ones(num_objs, dtype=torch.int64),
    }


def images(n: int, size: int, channels: int = 3) -> NestedTensor:
    return NestedTensor(
        torch.randn(n, channels, size, size), torch.zeros(n, size, size, dtype=torch.bool)
    )


def weighted_loss(loss_dict: dict, weight_dict: dict) -> torch.Tensor:
    return sum(loss_dict[k] * weight_dict[k] for k in loss_dict if k in weight_dict)


# DETR decoders start from tgt = 0, so layer 0's self-attention sees all-zero values and its
# in_proj weights get no gradient at any step (same in upstream DETR/RTAformer). Nothing else may.
STRUCTURALLY_DEAD = ("decoder.layers.0.self_attn.in_proj_weight",)


def run_steps(model, loss_fn, steps: int = 2) -> tuple[list[str], list[str]]:
    """AdamW steps. Returns (trainable params that never moved, frozen params that moved).

    Two steps, because zero-initialised layers (attention biases, RTAformer's DeltaScaleGate output)
    block the gradient to the layer before them until they have taken one step themselves.
    """
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    # weight_decay=0: a parameter then moves only if it received a non-zero gradient
    optimizer = torch.optim.AdamW(trainable.values(), lr=1e-3, weight_decay=0.0)
    for _ in range(steps):
        optimizer.zero_grad()
        loss = loss_fn()
        assert torch.isfinite(loss), f"non-finite loss {loss}"
        loss.backward()
        optimizer.step()
    params = dict(model.named_parameters())
    unmoved = [
        n
        for n in trainable
        if torch.equal(before[n], params[n]) and not n.endswith(STRUCTURALLY_DEAD)
    ]
    frozen_moved = [
        n for n in params if n not in trainable and not torch.equal(before[n], params[n])
    ]
    return unmoved, frozen_moved


def test_rtaformer_spatial_training_step():
    """Mirror upstream train_one_epoch_spatial: t and t_prev share a batch, losses are averaged."""
    torch.manual_seed(0)
    model, criterion, _ = build_one_stage_model("rtaformer", stage="spatial", **TINY_RTA)
    model.train()
    cur = [ag_target(seed=1)]
    # t_prev shows the same objects slightly shifted, so the contrastive loss finds matches
    shift = torch.tensor([0.02, -0.01, 0.0, 0.0])
    prev = [{**cur[0], "obj_boxes": cur[0]["obj_boxes"] + shift}]

    def loss_fn():
        out = model(images(2, RTA_IMG))  # [cur, prev] stacked along the batch dim
        out_t = {k: v[:1] for k, v in out.items() if torch.is_tensor(v)}
        out_p = {k: v[1:] for k, v in out.items() if torch.is_tensor(v)}
        out_t["aux_outputs"] = [{k: v[:1] for k, v in a.items()} for a in out["aux_outputs"]]
        out_p["aux_outputs"] = [{k: v[1:] for k, v in a.items()} for a in out["aux_outputs"]]
        out_t.update(proj_features_prev=out_p["proj_features"], prev_targets=prev)
        out_p.update(proj_features_prev=out_t["proj_features"], prev_targets=cur)
        loss_t, loss_p = criterion(out_t, cur), criterion(out_p, prev)
        assert loss_t["loss_contrastive"] != 0, "contrastive path was skipped"
        loss_dict = {k: (loss_t[k] + loss_p[k]) / 2 for k in loss_t}
        return weighted_loss(loss_dict, criterion.weight_dict)

    unmoved, frozen_moved = run_steps(model, loss_fn)
    assert not any(p.requires_grad for p in model.backbone.parameters()), "DINOv2 must be frozen"
    assert unmoved == [], unmoved
    assert frozen_moved == []


def test_rtaformer_temporal_training_step_freezes_spatial_stage():
    """Mirror upstream main.py + train_one_epoch_temporal: only `temporal` params train."""
    torch.manual_seed(0)
    model, criterion, _ = build_one_stage_model(
        "rtaformer", stage="temporal", num_ref_frames=2, **TINY_RTA
    )
    for name, p in model.named_parameters():
        p.requires_grad = "temporal" in name
    model.train()
    model.set_frozen_spatial_eval()
    assert any(p.requires_grad for p in model.parameters()), "freeze rule left nothing trainable"

    def loss_fn():
        out = model(images(1, RTA_IMG, channels=3 * 3))  # current frame + 2 reference frames
        return weighted_loss(criterion(out, [ag_target(seed=3)]), criterion.weight_dict)

    unmoved, frozen_moved = run_steps(model, loss_fn)
    assert unmoved == [], unmoved
    assert frozen_moved == []


def test_ag_target_matches_coco_ag_shapes():
    t = ag_target(num_objs=3)
    n = len(t["obj_labels"])
    assert t["boxes"].shape == (n + 1, 4) and t["labels"][0] == 1
    assert t["attn_labels"].sum(dim=1).eq(1).all()
    assert t["spatial_labels"].shape == (n, 6) and t["contacting_labels"].shape == (n, 17)


@pytest.mark.parametrize("num_objs", [0, 1, 4])
def test_rtaformer_criterion_handles_object_counts(num_objs):
    model, criterion, _ = build_one_stage_model("rtaformer", stage="spatial", **TINY_RTA)
    out = model(images(1, RTA_IMG))
    loss = weighted_loss(criterion(out, [ag_target(num_objs=num_objs)]), criterion.weight_dict)
    assert torch.isfinite(loss)
