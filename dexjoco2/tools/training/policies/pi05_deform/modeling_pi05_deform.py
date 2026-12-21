"""Encode fingertip deformation maps with ResNet18 for π0.5."""

import math

import torch
from torch import nn
from lerobot.policies.pi05.modeling_pi05 import get_gemma_config
from lerobot.utils.constants import OBS_STATE

from tools.training.common.policy_contract import FINGERS, MODES, TACTILE_SHAPE, tactile_keys
from ..pi05.modeling_pi05 import PI05Model, PI05Policy
from .configuration_pi05_deform import PI05DeformConfig
from .tactile_backbone import TactileRGB, TactileResNet18


HANDS = MODES["bimanual"]
SENSOR_IDS = {key: divmod(i, len(FINGERS)) for i, key in enumerate(tactile_keys(HANDS))}


class FingerMapEncoder(nn.Module):
    """Encode fingertip maps with a shared ResNet18 and separate hand and finger embeddings."""

    def __init__(self, config, width):
        super().__init__()
        self.keys = tuple(config.deform_keys)
        if not self.keys:
            raise ValueError("Bind deform_keys to the control mode before building pi05_deform")
        self.scale = config.deform_depth_scale_mm if config.tactile_encoding == "mm" else 255.0
        self.upper_bound = 15.0001 if config.tactile_encoding == "mm" else 255.0
        self.count = config.tokens_per_finger
        self.backbone = nn.Sequential(
            TactileRGB(),
            TactileResNet18(),
            nn.ReLU(),
            nn.Dropout(config.deform_dropout),
            nn.Linear(512, 256),
        )
        self.hand_embedding = nn.Embedding(len(HANDS), 256)
        self.finger_embedding = nn.Embedding(len(FINGERS), 256)
        # The two independent embeddings sum to the original 0.02 standard deviation.
        for embedding in (self.hand_embedding, self.finger_embedding):
            nn.init.normal_(embedding.weight, std=0.02 / math.sqrt(2))
        sensor_ids = torch.tensor([SENSOR_IDS[key] for key in self.keys], dtype=torch.long)
        self.register_buffer("sensor_ids", sensor_ids, persistent=False)
        self.expand = nn.Linear(256, 256 * self.count) if self.count > 1 else nn.Identity()
        self.projection = nn.Linear(256, width)

    @property
    def finger(self):
        """Finger vectors shared across hands, before adding hand identity."""
        return self.finger_embedding.weight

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
        depth = depth.reshape(-1, 1, *TACTILE_SHAPE).to(self.hand_embedding.weight.dtype) / self.scale
        features = self.backbone(depth).reshape(b, len(self.keys), 256)
        hand_ids, finger_ids = self.sensor_ids.unbind(dim=1)
        identity = self.hand_embedding(hand_ids) + self.finger_embedding(finger_ids)
        tokens = self.expand(features + identity.to(features.dtype)).reshape(b, len(self.keys) * self.count, 256)
        return self.projection(tokens)


class PI05DeformModel(PI05Model):
    encoder_class = FingerMapEncoder

    def __init__(self, config, rtc_processor=None):
        super().__init__(config, rtc_processor=rtc_processor)
        self.deform_encoder = self.encoder_class(config, get_gemma_config(config.paligemma_variant).width)
        # LeRobot 0.7.1 has one optional continuous prefix slot between images
        # and text. We supply already projected tokens via _prepare_memory_states.
        # Proprioceptive memory stays disabled so the normal state prompt is intact.
        self.proprio_history_proj = nn.Identity()

    def load_source_tactile_checkpoint(self, path):
        self.deform_encoder.backbone[1].load_univtac(path)


class PI05DeformPolicy(PI05Policy):
    name = "pi05_deform"
    config_class = PI05DeformConfig
    model_class = PI05DeformModel

    def _prepare_memory_states(self, batch):
        """Both training and action sampling call this before embed_prefix."""
        tokens = self.model.deform_encoder(batch)
        mask = torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        return tokens, mask
