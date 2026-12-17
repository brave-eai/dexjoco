"""Current-frame deformation maps for DexJoCo π0.5."""

from tools.training.common.policy_contract import tactile_keys


def bind_tactile(policy, sides, *, fresh):
    expected = tactile_keys(sides)
    if fresh and not policy.deform_keys:
        policy.deform_keys = expected
    if list(policy.deform_keys) != expected:
        raise ValueError(f"PI05 deform checkpoint requires ordered finger maps {expected}")
    return ("deform_map",)
