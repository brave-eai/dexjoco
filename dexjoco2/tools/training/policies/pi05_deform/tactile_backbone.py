"""ResNet18 for π0.5 fingertip deformation maps."""

import torch
from torch import nn
from torchvision.models.resnet import BasicBlock, ResNet
from torchvision.ops import FrozenBatchNorm2d
from torchvision.transforms.functional import resize


class TactileRGB(nn.Module):
    """Convert normalized depth maps to the input format used by UniVTAC."""

    def forward(self, depth):
        return resize(depth, [256, 256], antialias=True).repeat(1, 3, 1, 1)


class TactileResNet18(ResNet):
    def __init__(self):
        super().__init__(BasicBlock, [2, 2, 2, 2], num_classes=512, norm_layer=FrozenBatchNorm2d)

    @property
    def weight(self):
        """Keep the input convolution accessible through the original encoder interface."""
        return self.conv1.weight

    def load_univtac(self, path):
        weights = torch.load(path, map_location="cpu", weights_only=True)
        backbone = {key.removeprefix("backbone."): value for key, value in weights.items()
                    if key.startswith("backbone.")}
        if not backbone:
            raise ValueError("Expected UniVTAC encoder weights with backbone.* keys")
        self.load_state_dict(backbone, strict=True)
