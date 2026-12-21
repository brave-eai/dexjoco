from contextvars import ContextVar

import torch
from lerobot.policies.pi05.modeling_pi05 import PI05Policy as LeRobotPI05Policy
from lerobot.policies.pi05.modeling_pi05 import PI05Pytorch
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_TOKENS

from .configuration_pi05 import PI05Config
from .openpi_lora import configure_openpi_lora


# LeRobot's sampler calls denoise_step without the observation batch. Scope the
# mask and initial noise to one prediction, including all its Euler steps.
_arm_constraint = ContextVar("pi05_arm_constraint", default=None)


class PI05Model(PI05Pytorch):
    def denoise_step(self, prefix_pad_masks, past_key_values, x_t, timestep):
        constraint = _arm_constraint.get()
        if constraint is None or constraint[0] is not self:
            return super().denoise_step(prefix_pad_masks, past_key_values, x_t, timestep)

        _, inactive, noise = constraint
        # The normalized training target is zero on inactive dimensions:
        # x_t = (1 - t) * 0 + t * noise, with velocity dx_t/dt = noise.
        t = timestep.reshape(x_t.shape[0], -1, 1)
        x_t = torch.where(inactive, t * noise, x_t)
        velocity = super().denoise_step(prefix_pad_masks, past_key_values, x_t, timestep)
        return torch.where(inactive, noise, velocity)


class PI05Policy(LeRobotPI05Policy):
    config_class = PI05Config
    model_class = PI05Model
    name = "pi05_dex"
    use_native_pretrained_loader = True

    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        if config.dexjoco1_lora:
            configure_openpi_lora(self.model)

    @torch.no_grad()
    def predict_action_chunk(self, batch, *, noise=None, **kwargs):
        active = batch.get("active_dims")
        if active is None or self.config.output_features[ACTION].shape[0] != 62:
            return super().predict_action_chunk(batch, noise=noise, **kwargs)

        tokens = batch[OBS_LANGUAGE_TOKENS]
        if noise is None:
            shape = (len(tokens), self.config.chunk_size, self.config.max_action_dim)
            noise = self.model.sample_noise(shape, tokens.device)
        else:
            noise = noise.to(device=tokens.device, dtype=torch.float32)
        inactive = ~active.to(device=tokens.device, dtype=torch.bool)[:, None, :]
        if self.config.max_action_dim > 62:
            inactive = torch.nn.functional.pad(inactive, (0, self.config.max_action_dim - 62))
        token = _arm_constraint.set((self.model, inactive, noise))
        try:
            actions = super().predict_action_chunk(batch, noise=noise, **kwargs)
        finally:
            _arm_constraint.reset(token)
        return actions.masked_fill(inactive[..., :62], 0)
