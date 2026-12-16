from typing import Any

import torch

from lerobot.policies.act.processor_act import make_act_pre_post_processors
from lerobot.processor import PolicyAction, PolicyProcessorPipeline

from .configuration_act_tac import ACTTacConfig


def make_act_tac_pre_post_processors(
    config: ACTTacConfig,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    """Official ACT processors; raw tactile fields pass through without normalization."""
    config.validate_features()
    return make_act_pre_post_processors(config, dataset_stats)
