"""UniVTAC tactile tokens for the official LeRobot ACT policy."""


def bind_tactile(policy, sides, *, fresh):
    from tools.training.common.policy_contract import TACTILE_SHAPE, tactile_keys

    if not policy.use_tactile:
        return ()
    keys = tactile_keys(sides)
    if tuple(policy.tactile_shape) != TACTILE_SHAPE:
        raise ValueError(f"Deform maps must have shape {TACTILE_SHAPE}")
    if fresh:
        policy.tactile_keys = keys
    elif list(policy.tactile_keys) != keys:
        raise ValueError(f"Checkpoint tactile_keys must match the requested control sides: {keys}")
    return ("deform_map",)


def initialize_encoder(model, weights):
    model.model.load_source_tactile_checkpoint(weights)
    print(f"Loaded UniVTAC tactile encoder from {weights}", flush=True)
