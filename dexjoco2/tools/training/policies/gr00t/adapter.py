"""Dataset and runtime configuration checks for GR00T N1.7."""


def validate_training(cfg, width):
    policy = cfg.policy
    if policy.embodiment_tag != "new_embodiment" or policy.use_relative_actions or policy.action_decode_transform is not None:
        raise ValueError("GR00T requires new_embodiment, use_relative_actions=false, action_decode_transform=null")
    if min(policy.max_state_dim, policy.max_action_dim) < width:
        raise ValueError(f"GR00T padding must fit the {width}D state and action")
    if not cfg.resume and cfg.use_policy_training_preset and policy.max_steps != cfg.steps:
        raise ValueError("Set --policy.max_steps equal to --steps for GR00T warmup")
