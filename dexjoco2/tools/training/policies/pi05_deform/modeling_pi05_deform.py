"""LeFlexiTac-style tactile prefix conditioning for DexJoCo depth maps."""

import torch
from torch import nn
from lerobot.policies.pi05.modeling_pi05 import PI05Pytorch, get_gemma_config
from lerobot.utils.constants import OBS_STATE

from tools.training.common.policy_contract import TACTILE_SHAPE
from ..pi05.modeling_pi05 import PI05Policy
from .configuration_pi05_deform import PI05DeformConfig


class FingerMapEncoder(nn.Module):
    """Shared CNN over all pads, followed by finger-specific prefix embeddings."""

    def __init__(self, config, width):
        super().__init__()
        self.keys = tuple(config.deform_keys)
        if not self.keys:
            raise ValueError("Bind deform_keys to the control mode before building pi05_deform")
        self.scale = config.deform_depth_scale_mm if config.tactile_encoding == "mm" else 255.0
        self.upper_bound = 15.0001 if config.tactile_encoding == "mm" else 255.0
        self.count = config.tokens_per_finger
        # Preserve local peaks from small contact patches before the 3 CNN blocks.
        layers = [nn.MaxPool2d(4)]
        for channels, out in ((1, 32), (32, 64), (64, 128)):
            layers.extend([nn.Conv2d(channels, out, 3, padding=1, bias=False),
                           nn.BatchNorm2d(out), nn.ReLU(), nn.MaxPool2d(2)])
        self.backbone = nn.Sequential(
            *layers, nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(),
            nn.Linear(512, 512), nn.ReLU(), nn.Dropout(config.deform_dropout), nn.Linear(512, 256),
        )
        self.finger = nn.Parameter(torch.empty(len(self.keys), 256))
        nn.init.normal_(self.finger, std=0.02)
        self.expand = nn.Linear(256, 256 * self.count) if self.count > 1 else nn.Identity()
        self.projection = nn.Linear(256, width)

    def forward(self, batch):
        b = batch[OBS_STATE].shape[0]
        maps = []
        for key in self.keys:
            pad = batch.get(key)
            if pad is None or pad.shape != (b, *TACTILE_SHAPE) or not pad.is_floating_point():
                raise ValueError(f"Expected floating-point tactile map for {key}, shape {(b, *TACTILE_SHAPE)}")
            maps.append(pad)
        depth = torch.stack(maps, dim=1)
        if not ((depth >= 0) & (depth <= self.upper_bound)).all():
            raise ValueError(f"Deform maps must be finite and in [0, {self.upper_bound}]")
        depth = depth.reshape(-1, 1, *TACTILE_SHAPE).to(self.finger.dtype) / self.scale
        features = self.backbone(depth).reshape(b, len(self.keys), 256)
        tokens = self.expand(features + self.finger).reshape(b, len(self.keys) * self.count, 256)
        return self.projection(tokens)


class PI05DeformModel(PI05Pytorch):
    def __init__(self, config, rtc_processor=None):
        super().__init__(config, rtc_processor=rtc_processor)
        self.deform_encoder = FingerMapEncoder(config, get_gemma_config(config.paligemma_variant).width)
        # LeRobot 0.7.1 has one optional continuous prefix slot between images
        # and text. We supply already projected tokens via _prepare_memory_states.
        # Proprioceptive memory stays disabled so the normal state prompt is intact.
        self.proprio_history_proj = nn.Identity()


class PI05DeformPolicy(PI05Policy):
    name = "pi05_deform"
    config_class = PI05DeformConfig
    model_class = PI05DeformModel

    def _prepare_memory_states(self, batch):
        """Both training and action sampling call this before embed_prefix."""
        tokens = self.model.deform_encoder(batch)
        mask = torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        return tokens, mask
