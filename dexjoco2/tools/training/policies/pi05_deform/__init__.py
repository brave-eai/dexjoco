"""π0.5 with a ResNet18 tactile encoder."""

from tools.training.common.policy_contract import tactile_keys


def bind_tactile(policy, sides, *, fresh):
    expected = tactile_keys(sides)
    if fresh and not policy.deform_keys:
        policy.deform_keys = expected
    if list(policy.deform_keys) != expected:
        raise ValueError(f"PI05 deform checkpoint requires ordered finger maps {expected}")
    return ("deform_map",)


def initialize_encoder(model, weights):
    model.model.load_source_tactile_checkpoint(weights)
    print(f"Loaded UniVTAC tactile encoder from {weights}", flush=True)
