# Copyright 2024 Columbia Artificial Intelligence, Robotics Lab,
# and The HuggingFace Inc. team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from LeRobot 0.7.1 for DexJoCo2. See SOURCE.md for encoder provenance.
"""UniVTAC depth conditioning for the native LeRobot diffusion U-Net."""

from collections import deque
from dataclasses import replace
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint
from torchvision.transforms.functional import resize

from lerobot.policies.diffusion.modeling_diffusion import DiffusionModel, DiffusionPolicy
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import OBS_STATE

from .configuration_diffusion_deform import DiffusionDeformConfig, FINGERS, HANDS, SENSOR_IDS
from .tactile_backbone import TactileBackbone


class DiffusionDeformPolicy(DiffusionPolicy):
    config_class = DiffusionDeformConfig
    name = "diffusion_deform"

    def __init__(self, config: DiffusionDeformConfig, **kwargs):
        if not config.use_tactile:
            super().__init__(config, **kwargs)
            return

        # DiffusionPolicy constructs the plain U-Net unconditionally.
        PreTrainedPolicy.__init__(self, config)
        config.validate_features()
        self.diffusion = DiffusionDeformModel(config)
        self.reset()

    def reset(self):
        super().reset()
        if self.config.use_tactile:
            for key in self.config.tactile_keys:
                self._queues[key] = deque(maxlen=self.config.n_obs_steps)

    def select_action(self, batch, *, noise=None):
        if self.config.use_tactile:
            batch = dict(batch)
            for key in self.config.tactile_keys:
                depth = batch[key]
                if depth.ndim == 2:
                    depth = depth.unsqueeze(0)
                if depth.shape != (batch[OBS_STATE].shape[0], *self.config.tactile_shape):
                    raise ValueError(f"{key}: expected one depth map per environment, got {depth.shape}")
                batch[key] = depth
        return super().select_action(batch, noise=noise)


class DiffusionDeformModel(DiffusionModel):
    def __init__(self, config: DiffusionDeformConfig):
        state = config.robot_state_feature
        if state is None:
            raise ValueError("DP-Deform requires observation.state")
        tactile_dim = config.tactile_projection_dim * len(config.tactile_keys)
        extended = replace(state, shape=(state.shape[0] + tactile_dim,))
        super().__init__(replace(config, input_features={**config.input_features, OBS_STATE: extended}))
        self.config = config
        self.tactile_backbone = TactileBackbone(config.tactile_type, hidden_dim=512)
        self.tactile_input_proj = nn.Conv2d(512, 512, kernel_size=1)
        if config.use_finger_embedding:
            self.hand_embedding = nn.Embedding(len(HANDS), 512)
            self.finger_embedding = nn.Embedding(len(FINGERS), 512)
        # The output stays in tactile_keys order. A bilateral frame is [10, 24]
        # and becomes 240 values after flattening.
        self.tactile_projection = nn.Linear(512, config.tactile_projection_dim)

    def prepare_tactile(self, depth: Tensor, key: str) -> Tensor:
        if depth.ndim == 2:
            depth = depth.unsqueeze(0)
        if depth.ndim != 3 or tuple(depth.shape[-2:]) != tuple(self.config.tactile_shape):
            raise ValueError(f"{key}: expected [B, {self.config.tactile_shape}], got {tuple(depth.shape)}")
        if not depth.is_floating_point():
            raise TypeError(f"{key}: expected floating point depth, got {depth.dtype}")
        # These checks intentionally fail loudly on corrupt raw sensor input.
        if not torch.isfinite(depth).all():
            raise ValueError(f"{key}: depth contains NaN or infinity")
        scale = self.config.tactile_depth_scale_mm if self.config.tactile_encoding == "mm" else 255.0
        image = depth.float().unsqueeze(1) / scale
        image = resize(image, list(self.config.tactile_image_size), antialias=True)
        return image.repeat(1, 3, 1, 1)

    def _encode_sensor(self, image: Tensor, key: str) -> Tensor:
        features, positions = self.tactile_backbone(image)
        feature = self.tactile_input_proj(features[0])
        position = positions[0]
        if self.config.use_finger_embedding:
            hand, finger = SENSOR_IDS[key]
            identity = self.hand_embedding.weight[hand] + self.finger_embedding.weight[finger]
            position = position + identity.to(position.dtype)[None, :, None, None]

        fused = feature + position.to(feature.dtype)
        return self.tactile_projection(fused.mean(dim=(-2, -1)))

    def _prepare_global_conditioning(self, batch: dict[str, Tensor]) -> Tensor:
        """Project and concatenate ordered finger histories into DP."""
        b, steps = batch[OBS_STATE].shape[:2]
        conditions = [super()._prepare_global_conditioning(batch)]
        encoded = []
        for key in self.config.tactile_keys:
            depth = batch[key]
            if steps == 1 and depth.ndim == 3:
                depth = depth.unsqueeze(1)
            if depth.shape != (b, steps, *self.config.tactile_shape):
                raise ValueError(f"{key}: expected [B, T, H, W] matching state history, got {depth.shape}")
            image = self.prepare_tactile(depth.flatten(0, 1), key)
            if self.config.gradient_checkpointing and self.training:
                feature = checkpoint(self._encode_sensor, image, key, use_reentrant=False)
            else:
                feature = self._encode_sensor(image, key)
            encoded.append(feature.reshape(b, steps, -1))

        conditions.append(torch.stack(encoded, dim=2).flatten(1))
        return torch.cat(conditions, dim=1)

    def load_source_tactile_checkpoint(self, path: str | Path) -> None:
        state = torch.load(path, map_location="cpu", weights_only=True)
        state = {
            key.removeprefix("backbone."): value
            for key, value in state.items()
            if key.startswith("backbone.")
        }
        if self.config.tactile_type == "full":
            state = {key: value for key, value in state.items() if not key.startswith("fc.")}
        if not state:
            raise ValueError("Expected a UniVTAC Tactile state_dict with backbone.* keys")
        self.tactile_backbone.backbone.load_state_dict(state, strict=True)
