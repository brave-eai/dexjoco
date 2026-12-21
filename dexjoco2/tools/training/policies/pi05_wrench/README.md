# π0.5 with single-frame fingertip forces and torques

This [π0.5](../pi05/README.md) variant adds the current fingertip forces and torques to the robot state in the prompt. A [LeRobot download](../../README.md#download-lerobot-data) with `--modalities rgb` includes these readings.

| Control mode | State components in input order | State dimensions | Action dimensions used |
| --- | --- | --- | --- |
| `single_right` | Robot state, then right-hand forces and torques | 61 | 31 |
| `bimanual` | Robot state for both hands, then right-hand and left-hand forces and torques | 122 | 62 |

Each hand contributes 30 values. The five fingers appear in thumb, index, middle, ring and pinky order, each with Fx, Fy, Fz (N) and Tx, Ty, Tz (N·m) in the fingertip's local frame.

## Training

Run these two-GPU examples from `dexjoco2/` with the [π0.5 extra](../../README.md#choose-a-policy) installed in `lerobot`.

### Single task

[Download `childproof_bottle`](../../README.md#download-lerobot-data). The robot uses both arms to open the bottle.

```bash
torchrun --standalone --nproc_per_node=2 -m tools.training.single_task.train \
  --config_path=tools/training/single_task/configs/pi05_wrench.json \
  --task childproof_bottle --control-mode bimanual --policy.device=cuda \
  --dataset.root=datasets/lerobot/childproof_bottle \
  --dataset.video_backend=pyav --batch_size=1 --output_dir=outputs/bottle-pi05-wrench
```

### Multiple tasks

[Merge the bottle and screwdriving tasks](../../multi_task/README.md#download-and-merge-tasks) using the same RGB and tactile selections for both.

```bash
torchrun --standalone --nproc_per_node=2 -m tools.training.multi_task.train \
  --config_path=tools/training/multi_task/configs/pi05_wrench.json \
  --dataset.root=datasets/lerobot/joint \
  --policy.device=cuda --dataset.video_backend=pyav --batch_size=1 \
  --output_dir=outputs/joint-pi05-wrench
```

## Evaluation

For [single-task evaluation](../../README.md#connect-to-isaac-sim-for-online-evaluation), add `--tactile-modalities finger_wrench` to the `dexjoco2-prepare-env` command. [Multi-task evaluation](../../multi_task/README.md#evaluation) selects this input automatically.

By default, the policy predicts and executes 50 steps per call. Reduce `--policy.n_action_steps` to replan more frequently using tactile feedback.
