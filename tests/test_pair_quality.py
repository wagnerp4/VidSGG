import torch

from m3sgg2.models.one_stage.common.pair_quality import PairQualityHead, quality_targets


def _batch():
    box = torch.tensor([[0.5, 0.5, 0.2, 0.2]])
    outputs = {
        "pred_sub_boxes": torch.tensor([[[0.5, 0.5, 0.2, 0.2], [0.5, 0.5, 0.2, 0.2], [0.1, 0.1, 0.1, 0.1]]]),
        "pred_obj_boxes": torch.tensor([[[0.5, 0.5, 0.2, 0.2], [0.55, 0.5, 0.2, 0.2], [0.1, 0.1, 0.1, 0.1]]]),
        "pred_obj_logits": torch.tensor([[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]]]),
    }
    targets = [{"sub_boxes": box.repeat(2, 1), "obj_boxes": box.repeat(2, 1), "obj_labels": torch.tensor([0, 0])}]
    return outputs, targets, [(torch.tensor([0, 1]), torch.tensor([0, 1]))]


def test_quality_targets_modes():
    outputs, targets, indices = _batch()
    assert quality_targets(outputs, targets, indices, "binary").tolist() == [[1.0, 1.0, 0.0]]
    iou = quality_targets(outputs, targets, indices, "iou")[0]
    assert iou[0] == 1.0 and 0.5 < iou[1] < 1.0 and iou[2] == 0.0  # obj box shifted by a quarter width
    cls = quality_targets(outputs, targets, indices, "iou_cls")[0]
    assert cls[0] == 1.0 and cls[1] == 0.0  # query 1 predicts class 1, GT is class 0
    many = quality_targets(outputs, targets, [(torch.tensor([0]), torch.tensor([0]))], "any")[0]
    assert many.tolist() == [1.0, 0.0, 0.0]  # query 1 overlaps but has the wrong class


def test_head_shape():
    head = PairQualityHead(d_model=8, hidden=16)
    assert head(torch.randn(2, 5, 8), torch.randn(2, 5, 8)).shape == (2, 5)
