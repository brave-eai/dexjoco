"""Initialize DexJoCo PI05 policies from base weights."""

from pathlib import Path


def uses_base_weights(cfg, policy_path, width):
    if cfg.resume:
        return False
    policy = cfg.policy
    if not policy.pretrained_path:
        raise ValueError("pi0.5 requires pretrained base weights")
    if not policy_path:
        return True
    if (Path(policy_path) / "integration.json").is_file():
        return False
    return policy.action_feature is None or tuple(policy.action_feature.shape) != (width,)


def prepare_base_config(policy, width):
    state_width = width + 30 * len(getattr(policy, "tactile_sides", ()))
    policy.max_state_dim = max(state_width, policy.max_state_dim)
    policy.max_action_dim = max(width, policy.max_action_dim)
    policy.input_features = {}
    policy.output_features = {}


def initialize(factory, **kwargs):
    from .weights import load_pretrained

    kwargs["defer_weight_load"] = True
    model = factory(**kwargs)
    load_pretrained(model)
    return model


def base_processors(policy_cfg, dataset_stats, rename_map):
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.processor.rename_processor import RenameObservationsProcessorStep

    pre, post = make_pre_post_processors(policy_cfg, dataset_stats=dataset_stats)
    for step in pre.steps:
        if isinstance(step, RenameObservationsProcessorStep):
            step.rename_map = dict(rename_map)
    return pre, post
