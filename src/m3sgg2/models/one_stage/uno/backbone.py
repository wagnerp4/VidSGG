from collections import OrderedDict

import torch
import torch.nn.functional as F
import torchvision
from torch import nn
from torchvision.models._utils import IntermediateLayerGetter
from typing import Dict, List

from m3sgg2.models.one_stage.common.misc import NestedTensor, is_main_process

from m3sgg2.models.one_stage.common.position_encoding import build_position_encoding

from m3sgg2.models.one_stage.uno.dinov2 import vision_transformers as vitsv2
# vitsv1 optional (not bundled upstream)

class FrozenBatchNorm2d(torch.nn.Module):
    def __init__(self, n):
        super(FrozenBatchNorm2d, self).__init__()
        self.register_buffer("weight", torch.ones(n))
        self.register_buffer("bias", torch.zeros(n))
        self.register_buffer("running_mean", torch.zeros(n))
        self.register_buffer("running_var", torch.ones(n))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        num_batches_tracked_key = prefix + 'num_batches_tracked'
        if num_batches_tracked_key in state_dict:
            del state_dict[num_batches_tracked_key]

        super(FrozenBatchNorm2d, self)._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs)

    def forward(self, x):
        w = self.weight.reshape(1, -1, 1, 1)
        b = self.bias.reshape(1, -1, 1, 1)
        rv = self.running_var.reshape(1, -1, 1, 1)
        rm = self.running_mean.reshape(1, -1, 1, 1)
        eps = 1e-5
        scale = w * (rv + eps).rsqrt()
        bias = b - rm * scale
        return x * scale + bias


class BackboneBase(nn.Module):

    def __init__(self, backbone: nn.Module):
        super().__init__()
        for name, parameter in backbone.named_parameters():
            parameter.requires_grad_(False)
        self.body = backbone

    def forward(self, tensor_list: NestedTensor):
        t = tensor_list.tensors
        if t.dim() == 5 and t.shape[1] == 1:
            t = t.squeeze(1)
        x = self.body(t)
        out: Dict[str, NestedTensor] = {}
        m = tensor_list.mask
        # mask = F.interpolate(m[None].float(), size=x.shape[-2:]).to(torch.bool)[0]
        out = NestedTensor(x, m)
        return out


class MLPProjector(nn.Module):
    def __init__(self, intput_dim: int, out_dim: int) -> None:
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(intput_dim, out_dim, bias=True),
            nn.GELU(),
            nn.Linear(out_dim, out_dim, bias=True),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.projector(features)


class Backbone(BackboneBase):
    def __init__(self, args: str):
        backbone = build_dino(args)
        super().__init__(backbone)


class Joiner(nn.Sequential):
    def __init__(self, backbone, position_embedding):
        super().__init__(backbone, position_embedding)

    def forward(self, tensor_list: NestedTensor):
        xs = self[0](tensor_list)
        out: List[NestedTensor] = []
        pos = []
        for name, x in xs.items():
            out.append(x)
            pos.append(self[1](x).to(x.tensors.dtype))

        return out, pos


def build_backbone(args):
    model = Backbone(args)
    return model


def build_dino(args):
    """Build UNO's DINOv2 ViT backbone cleanly without hardcoded paths."""
    dino_type = getattr(args, "dino_type", "vit_base")
    img_size = getattr(args, "img_size", 518)
    model = vitsv2.__dict__[dino_type](
        img_size=img_size,
        patch_size=14,
        init_values=1.0,
        block_chunks=0,
        num_register_tokens=0,
    )
    weight_path = getattr(args, "backbone_weights", "")
    if weight_path:
        ckpt = torch.load(weight_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt, strict=True)
    return model
