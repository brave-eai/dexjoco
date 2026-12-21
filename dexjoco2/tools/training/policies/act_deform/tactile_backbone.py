# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
# Adapted from UniVTAC commit 0dafa10262e22f486f160a55d6f11aeab12d8e7b.
# See SOURCE.md, LICENSE.UniVTAC, and LICENSE.ACT in this directory.
"""Source-faithful UniVTAC inference branch (unused pretraining decoders omitted)."""

import math

import torch
from torch import nn
from torchvision.models import resnet18
from torchvision.models._utils import IntermediateLayerGetter


class FrozenBatchNorm2d(torch.nn.Module):
    """
    BatchNorm2d where the batch statistics and the affine parameters are fixed.

    Copy-paste from torchvision.misc.ops with added eps before rqsrt,
    without which any other policy_models than torchvision.policy_models.resnet[18,34,50,101]
    produce nans.
    """

    def __init__(self, n):
        super().__init__()
        self.register_buffer("weight", torch.ones(n))
        self.register_buffer("bias", torch.zeros(n))
        self.register_buffer("running_mean", torch.zeros(n))
        self.register_buffer("running_var", torch.ones(n))

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        num_batches_tracked_key = prefix + "num_batches_tracked"
        if num_batches_tracked_key in state_dict:
            del state_dict[num_batches_tracked_key]

        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def forward(self, x):
        # move reshapes to the beginning
        # to make it fuser-friendly
        w = self.weight.reshape(1, -1, 1, 1)
        b = self.bias.reshape(1, -1, 1, 1)
        rv = self.running_var.reshape(1, -1, 1, 1)
        rm = self.running_mean.reshape(1, -1, 1, 1)
        eps = 1e-5
        scale = w * (rv + eps).rsqrt()
        bias = b - rm * scale
        return x * scale + bias


class PositionEmbeddingSine(nn.Module):
    """
    This is a more standard version of the position embedding, very similar to the one
    used by the Attention is all you need paper, generalized to work on images.
    """

    def __init__(self, num_pos_feats=64, temperature=10000, normalize=False, scale=None):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        if scale is None:
            scale = 2 * math.pi
        self.scale = scale

    def forward(self, tensor):
        x = tensor
        # mask = tensor_list.mask
        # assert mask is not None
        # not_mask = ~mask

        not_mask = torch.ones_like(x[0, [0]])
        y_embed = not_mask.cumsum(1, dtype=torch.float32)
        x_embed = not_mask.cumsum(2, dtype=torch.float32)
        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale

        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)

        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)
        return pos


class TactileBackbone(nn.Module):
    """Same architecture and state-dict keys as UniVTAC TactileBackbone.

    Upstream constructs Tactile(...), then keeps only Tactile.backbone.
    Construct that identical ResNet directly to avoid allocating discarded decoders.
    """

    def __init__(self, tactile_type: str = "feat", hidden_dim: int = 512):
        super().__init__()
        self.tactile_type = tactile_type
        self.num_channels = 512
        backbone = resnet18(num_classes=512, norm_layer=FrozenBatchNorm2d)
        if tactile_type == "feat":
            self.backbone = backbone
            self.position_embedding = nn.Embedding(1, 512)
        elif tactile_type == "full":
            self.backbone = IntermediateLayerGetter(backbone, return_layers={"layer4": "0"})
            self.position_embedding = PositionEmbeddingSine(hidden_dim // 2, normalize=True)
        else:
            raise ValueError(tactile_type)

    def forward(self, x):
        feat, pos = [], []
        if self.tactile_type == "full":
            xs = self.backbone(x)
            for x in xs.values():
                feat.append(x)
                pos.append(self.position_embedding(x).to(x.dtype))
        else:
            xs = self.backbone(x)
            feat.append(xs.unsqueeze(2).unsqueeze(3))
            pos.append(self.position_embedding.weight.unsqueeze(-1).unsqueeze(-1))
        return feat, pos
