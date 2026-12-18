from typing import Any

import torch

from lerobot.policies.diffusion.processor_diffusion import make_diffusion_pre_post_processors
from lerobot.processor import PolicyAction, PolicyProcessorPipeline

from .configuration_diffusion_deform import DiffusionDeformConfig


def make_diffusion_deform_pre_post_processors(
    config: DiffusionDeformConfig,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    config.validate_features()
    return make_diffusion_pre_post_processors(config, dataset_stats)
