import torch

from m3sgg2.models.one_stage.common.predicate_refiner import (
    NUM_GEOMETRY,
    PredicateRefiner,
    box_geometry,
)


def _outputs(b=2, q=3, d=8):
    torch.manual_seed(0)
    return {"pred_sub_boxes": torch.rand(b, q, 4) * 0.5 + 0.2, "pred_obj_boxes": torch.rand(b, q, 4) * 0.5 + 0.2,
            "pred_attn_logits": torch.randn(b, q, 4), "pred_spatial_logits": torch.randn(b, q, 6),
            "pred_contacting_logits": torch.randn(b, q, 17), "ins_hidden": torch.randn(b, q, d),
            "rel_hidden": torch.randn(b, q, d)}


def test_untrained_refiner_is_identity():
    out = _outputs()
    for ref, extra in ((PredicateRefiner(d_model=8), None), (PredicateRefiner(d_model=8, num_extra=2,
                                                                              use_states=False), torch.rand(2, 3, 2))):
        refined = ref(out, extra)
        for k in ("pred_attn_logits", "pred_spatial_logits", "pred_contacting_logits"):
            assert torch.equal(refined[k], out[k])
        assert refined["pred_sub_boxes"] is out["pred_sub_boxes"]


def test_box_geometry():
    sub = torch.tensor([0.5, 0.5, 0.2, 0.4])
    g = box_geometry(sub, sub)
    assert g.shape == (NUM_GEOMETRY,)
    assert torch.allclose(g[:6], torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 1.0]))
    below = box_geometry(sub, torch.tensor([0.5, 0.9, 0.2, 0.2]))
    assert torch.isclose(below[1], torch.tensor(1.0)) and below[4] == 0.0  # object one subject-height lower, no overlap


def test_box_depth_features_reads_inside_boxes():
    from m3sgg2.models.one_stage.common.predicate_refiner import NUM_DEPTH, box_depth_features

    depth = torch.zeros(1, 20, 40)
    depth[:, :, 20:] = 2.0  # right half is closer
    sub = torch.tensor([[[0.25, 0.5, 0.2, 0.5]]])
    obj = torch.tensor([[[0.75, 0.5, 0.2, 0.5]]])
    f = box_depth_features(depth, sub, obj)[0, 0]
    assert f.shape == (NUM_DEPTH,)
    assert torch.allclose(f[:6], torch.tensor([0.0, 0.0, 0.0, 2.0, 2.0, 2.0]))
    assert torch.isclose(f[6], torch.tensor(2.0))
