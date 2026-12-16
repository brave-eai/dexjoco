# Copyright 2024 Tony Z. Zhao and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Adapted for DexJoCo2 tactile observations.

from pathlib import Path

import torch
from torch import Tensor, nn
from torchvision.transforms.functional import resize

from lerobot.policies.act.modeling_act import ACT, ACTPolicy, ACTTemporalEnsembler
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_IMAGES, OBS_STATE

from .configuration_act_deform import ACTDeformConfig, FINGERS, HANDS, SENSOR_IDS
from .tactile_backbone import TactileBackbone


class ACTDeformPolicy(ACTPolicy):
    """Inherits official ACT loss, optimizer groups, action queue, and persistence."""

    config_class = ACTDeformConfig
    name = "act_deform"

    def __init__(self, config: ACTDeformConfig, **kwargs):
        if not config.use_tactile:
            super().__init__(config, **kwargs)
            return

        # ACTPolicy constructs a plain ACT unconditionally. Build just one network.
        PreTrainedPolicy.__init__(self, config)
        config.validate_features()
        self.model = ACTDeform(config)
        if config.temporal_ensemble_coeff is not None:
            self.temporal_ensembler = ACTTemporalEnsembler(config.temporal_ensemble_coeff, config.chunk_size)
        self.reset()


class ACTDeform(ACT):
    def __init__(self, config: ACTDeformConfig):
        super().__init__(config)
        self.tactile_backbone = TactileBackbone(config.tactile_type, config.dim_model)
        self.tactile_input_proj = nn.Conv2d(512, config.dim_model, kernel_size=1)
        if config.use_finger_embedding:
            self.hand_embedding = nn.Embedding(len(HANDS), config.dim_model)
            self.finger_embedding = nn.Embedding(len(FINGERS), config.dim_model)

    def _latent(self, batch, batch_size):
        if not (self.config.use_vae and self.training):
            return self.encoder_latent_input_proj.weight.new_zeros(batch_size, self.config.latent_dim), (None, None)
        if ACTION not in batch:
            raise ValueError("ACT-Deform training with the VAE requires actions")

        prefix = [self.vae_encoder_cls_embed.weight.expand(batch_size, 1, -1)]
        if self.config.robot_state_feature:
            prefix.append(self.vae_encoder_robot_state_input_proj(batch[OBS_STATE]).unsqueeze(1))
        actions = self.vae_encoder_action_input_proj(batch[ACTION])
        padding = nn.functional.pad(batch["action_is_pad"], (len(prefix), 0), value=False)
        cls = self.vae_encoder(
            torch.cat([*prefix, actions], dim=1).transpose(0, 1),
            pos_embed=self.vae_encoder_pos_enc.detach().transpose(0, 1),
            key_padding_mask=padding,
        )[0]
        mu, log_var = self.vae_encoder_latent_output_proj(cls).chunk(2, dim=-1)
        return mu + log_var.div(2).exp() * torch.randn_like(mu), (mu, log_var)

    def forward(self, batch):
        batch_size = batch[OBS_IMAGES][0].shape[0] if OBS_IMAGES in batch else batch[OBS_ENV_STATE].shape[0]
        latent, stats = self._latent(batch, batch_size)
        tokens = [self.encoder_latent_input_proj(latent)]
        positions = list(self.encoder_1d_feature_pos_embed.weight.unsqueeze(1))
        if self.config.robot_state_feature:
            tokens.append(self.encoder_robot_state_input_proj(batch[OBS_STATE]))
        if self.config.env_state_feature:
            tokens.append(self.encoder_env_state_input_proj(batch[OBS_ENV_STATE]))
        if self.config.image_features:
            for image in batch[OBS_IMAGES]:
                features = self.backbone(image)["feature_map"]
                pos = self.encoder_cam_feat_pos_embed(features).to(dtype=features.dtype)
                tokens.extend(self.encoder_img_feat_input_proj(features).flatten(2).permute(2, 0, 1))
                positions.extend(pos.flatten(2).permute(2, 0, 1))

        self._append_tactile(batch, tokens, positions)
        pos_embed = torch.stack(positions)
        memory = self.encoder(torch.stack(tokens), pos_embed=pos_embed)
        decoded = self.decoder(
            pos_embed.new_zeros(self.config.chunk_size, batch_size, self.config.dim_model),
            memory,
            encoder_pos_embed=pos_embed,
            decoder_pos_embed=self.decoder_pos_embed.weight.unsqueeze(1),
        )
        return self.action_head(decoded.transpose(0, 1)), stats

    def prepare_tactile(self, depth: Tensor, key: str) -> Tensor:
        """Input adapter only: continuous millimetres -> three identical channels.

        No uint8 conversion, clipping, colormap, or ImageNet normalization. Resize
        matches the upstream 256x256 tactile input size, with float precision.
        """
        if depth.ndim == 2:
            depth = depth.unsqueeze(0)
        if depth.ndim != 3 or tuple(depth.shape[-2:]) != tuple(self.config.tactile_shape):
            raise ValueError(f"{key}: expected [B, {self.config.tactile_shape}], got {tuple(depth.shape)}")
        if not depth.is_floating_point():
            raise TypeError(f"{key}: expected floating point depth, got {depth.dtype}")
        # These checks intentionally fail loudly on corrupt raw sensor input.
        if not torch.isfinite(depth).all():
            raise ValueError(f"{key}: depth contains NaN or infinity")
        image = depth.float().unsqueeze(1) / self.config.tactile_depth_scale_mm
        image = resize(image, list(self.config.tactile_image_size), antialias=True)
        return image.repeat(1, 3, 1, 1)

    def _append_tactile(
        self, batch: dict[str, Tensor], tokens: list[Tensor], positions: list[Tensor]
    ) -> None:
        for key in self.config.tactile_keys:
            if key not in batch:
                raise KeyError(f"Missing tactile observation: {key}")
            image = self.prepare_tactile(batch[key], key)
            if image.shape[0] != tokens[0].shape[0]:
                raise ValueError(f"{key}: tactile batch size differs from robot/camera batch")
            features, pos = self.tactile_backbone(image)
            feature = self.tactile_input_proj(features[0]).flatten(2).permute(2, 0, 1)
            position = pos[0].flatten(2).permute(2, 0, 1)
            if self.config.use_finger_embedding:
                hand, finger = SENSOR_IDS[key]
                # Broadcast the same sensor identity across every spatial token in full mode.
                identity = self.hand_embedding.weight[hand] + self.finger_embedding.weight[finger]
                position = position + identity.to(position.dtype)
            tokens.extend(feature.unbind(0))
            positions.extend(position.unbind(0))

    def load_source_tactile_checkpoint(self, path: str | Path) -> None:
        """Load a UniVTAC Tactile pretraining state dict (decoders are unused).

        Call before training, then save_pretrained normally. This optional import
        never changes config or creates a dependency on the original file at reload.
        """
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
