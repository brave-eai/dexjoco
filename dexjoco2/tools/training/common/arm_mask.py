"""Inactive-arm handling for 62D LeRobot training and deployment."""
from copy import copy
from dataclasses import dataclass, replace
from types import MethodType

import torch
from lerobot.lerobot_types import TransitionKey
from lerobot.processor import NormalizerProcessorStep, ProcessorStep, ProcessorStepRegistry
from lerobot.utils.constants import OBS_IMAGES, OBS_STATE


def enabled(contract):
    return bool(contract.get("inactive_left") or contract.get("inactive_left_ranges"))


@ProcessorStepRegistry.register(name="dexjoco_arm_mask")
@dataclass
class ArmMask(ProcessorStep):
    """Run after normalization and before PI05 turns state into text."""

    right_only: bool | None
    right_tasks: list[str]
    wrists_first: bool

    def get_config(self):
        return dict(right_only=self.right_only, right_tasks=self.right_tasks,
                    wrists_first=self.wrists_first)

    def transform_features(self, features):
        return features

    def __call__(self, transition):
        obs = dict(transition[TransitionKey.OBSERVATION])
        comp = dict(transition[TransitionKey.COMPLEMENTARY_DATA])
        state_key = "state" if "state" in obs else OBS_STATE  # GR00T packs and pads state.
        state = obs[state_key]
        inactive = comp.pop("left_arm_is_pad", None)
        if inactive is None:
            if self.right_only is None or transition.get(TransitionKey.ACTION) is not None:
                raise ValueError("Missing episode or evaluation task arm mask")
            inactive = [self.right_only] * len(state)
        inactive = torch.as_tensor(inactive, device=state.device, dtype=torch.bool).reshape(len(state))

        def zero_left(x, *, state_layout=False):
            mask = inactive.to(x.device).view(-1, *([1] * (x.ndim - 1)))
            if state_layout and self.wrists_first:
                # Legacy state is [right wrist, left wrist, right hand, left hand].
                dims = torch.arange(x.shape[-1], device=x.device)
                mask = mask & (((dims >= 9) & (dims < 18)) | (dims >= 40))
            else:
                mask = mask & (torch.arange(x.shape[-1], device=x.device) >= 31)
            return x.masked_fill(mask, 0)

        obs[state_key] = zero_left(state, state_layout=True)
        for key, value in obs.items():
            if key.startswith(("observation.tactile.left.", "observation.finger_wrench.left")):
                mask = inactive.to(value.device).view(-1, *([1] * (value.ndim - 1)))
                obs[key] = value.masked_fill(mask, 0)

        result = dict(transition)
        if (action := transition.get(TransitionKey.ACTION)) is not None:
            result[TransitionKey.ACTION] = zero_left(action)
            if "action_mask" in comp:
                # Preserve GR00T's own time and dimension padding.
                comp["action_mask"] = zero_left(comp["action_mask"])
            else:
                comp["active_dims"] = zero_left(torch.ones_like(action[:, 0], dtype=torch.bool))
        elif self.right_only or "left_arm_is_pad" in transition[TransitionKey.COMPLEMENTARY_DATA]:
            # Inference has no target tensor. Expose the same 62D action mask as training.
            comp["active_dims"] = zero_left(torch.ones(len(state), 62, device=state.device, dtype=torch.bool))
        result[TransitionKey.OBSERVATION] = obs
        result[TransitionKey.COMPLEMENTARY_DATA] = comp
        return result


def for_task(pre, name):
    """Bind live evaluation by task ID, independently of prompts or episode indices."""
    if not any(isinstance(s, ArmMask) and s.right_tasks for s in getattr(pre, "steps", ())):
        return pre
    result = copy(pre)
    result.steps = [replace(s, right_only=name in s.right_tasks) if isinstance(s, ArmMask) else s
                    for s in pre.steps]
    return result


def install_processor(pre, contract):
    mask = ArmMask(contract.get("inactive_left"),
                   [row[2] for row in contract.get("inactive_left_ranges", ())],
                   contract["state_layout"] == "wrists_then_hands")
    for i, step in enumerate(pre.steps):
        if isinstance(step, ArmMask):
            pre.steps[i] = mask
            return
    for i, step in enumerate(pre.steps):
        if isinstance(step, NormalizerProcessorStep) or type(step).__name__ == "GrootN17PackInputsStep":
            pre.steps.insert(i + 1, mask)
            return
    raise ValueError("Cannot locate the state normalization step for inactive arm masking")


def per_sample(error, batch, prefix=None):
    """Give each example equal weight regardless of active hands or valid horizon."""
    valid = batch["active_dims"][:, None, :]
    if "action_is_pad" in batch:
        valid = valid & ~batch["action_is_pad"].bool().unsqueeze(-1)
    if prefix is not None:
        valid = valid & ~prefix.unsqueeze(-1)
    valid = valid.expand_as(error)
    return (error * valid).sum((1, 2)) / valid.sum((1, 2)).clamp_min(1)


def act_forward(self, batch):
    if self.config.image_features:
        batch = {**batch, OBS_IMAGES: [batch[key] for key in self.config.image_features]}
    pred, (mu, logvar) = self.model(batch)
    loss = per_sample((batch["action"] - pred).abs(), batch).mean()
    metrics = {"l1_loss": loss.item()}
    if self.config.use_vae and logvar is not None:
        kl = -0.5 * (1 + logvar - mu.square() - logvar.exp()).sum(-1).mean()
        metrics["kld_loss"] = kl.item()
        loss = loss + self.config.kl_weight * kl
    return loss, metrics


def diffusion_loss(self, batch):
    target = batch["action"]
    noise = torch.randn_like(target)
    steps = torch.randint(self.noise_scheduler.config.num_train_timesteps, (len(target),), device=target.device)
    noisy = self.noise_scheduler.add_noise(target, noise, steps)
    pred = self.unet(noisy, steps, global_cond=self._prepare_global_conditioning(batch))
    if self.config.prediction_type == "epsilon":
        target = noise
    elif self.config.prediction_type != "sample":
        raise ValueError(f"Unsupported diffusion prediction {self.config.prediction_type}")
    return per_sample((pred - target).square(), batch).mean()


def pi05_forward(self, batch, reduction="mean"):
    from lerobot.policies.pi05.modeling_pi05 import _sample_training_rtc_prefix_mask
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    images, image_masks = self._preprocess_images(batch)
    states, state_masks = self._prepare_memory_states(batch)
    actions = self.prepare_action(batch)
    noise = self.model.sample_noise(actions.shape, actions.device)
    time = self.model.sample_time(len(actions), actions.device)
    prefix = _sample_training_rtc_prefix_mask(len(actions), actions.shape[1],
                                              self.config.rtc_training_max_delay, actions.device)
    error = self.model.forward(images, image_masks, batch[OBS_LANGUAGE_TOKENS],
                               batch[OBS_LANGUAGE_ATTENTION_MASK], actions, noise, time,
                               prefix_mask=prefix, states=states, state_masks=state_masks)
    losses = per_sample(error[:, :, :batch["action"].shape[-1]], batch, prefix)
    loss = losses.mean()
    return (losses if reduction == "none" else loss), {"loss": loss.item()}


def install_loss(model, policy_type):
    """Adapt only this model instance. Preserve native checkpoints and inference methods."""
    if policy_type in ("act", "act_deform"):
        model.forward = MethodType(act_forward, model)
    elif policy_type in ("diffusion", "diffusion_deform"):
        model.diffusion.compute_loss = MethodType(diffusion_loss, model.diffusion)
    elif policy_type in ("pi05_dex", "pi05_wrench", "pi05_deform"):
        model.forward = MethodType(pi05_forward, model)
    elif policy_type != "groot":
        raise ValueError(f"No inactive-arm loss adapter for {policy_type}")
