"""Single-frame fingertip wrench inputs for PI05."""

from tools.training.common.policy_contract import WRENCH_SHAPE, tactile_features


def bind_tactile(policy, sides, *, fresh):
    sides = tuple(sides)
    if fresh and not policy.tactile_sides:
        policy.tactile_sides = sides
    if tuple(policy.tactile_sides) != sides:
        raise ValueError(f"PI05 tactile checkpoint requires {policy.tactile_sides}, got {sides}")
    return ("finger_wrench",)


def set_training_stats(train, validation, sides):
    """Use selected training rows only. Keep the on-disk data and raw observation schema unchanged."""
    import numpy as np

    from tools.training.common.tactile_frames import sensor_values

    table = train.hf_dataset.data
    keys = tactile_features(sides, ("finger_wrench",))
    for key in ("observation.state", *keys):
        column = table.column(key).combine_chunks()
        if key == "observation.state":
            values = column.flatten().to_numpy().reshape(len(column), -1)
        else:
            values = sensor_values(column, WRENCH_SHAPE)
        q = np.quantile(values, [0.01, 0.10, 0.90, 0.99], axis=0).astype(np.float32)
        train.meta.stats[key] = dict(min=values.min(0), max=values.max(0), mean=values.mean(0),
                                     std=values.std(0), count=np.array([len(values)]),
                                     q01=q[0], q10=q[1], q90=q[2], q99=q[3])
        if validation is not None:
            validation.meta.stats[key] = train.meta.stats[key]
    print(f"PI05_WRENCH sides={sides} state_dim={61 * len(sides)} action_dim={31 * len(sides)} "
          f"train_rows={len(train)}", flush=True)
