# π0.5 with single-frame fingertip forces and torques

This [π0.5](../pi05/README.md) variant adds fingertip forces and torques to the state prompt. Each `observation.finger_wrench.<side>` contains five rows in thumb, index, middle, ring and pinky order. Each row contains Fx, Fy, Fz (N) and Tx, Ty, Tz (N·m) in the local frame of the elastomer.

| Control mode | State components in input order | State dimensions | Action dimensions used |
| --- | --- | --- | --- |
| `single_right` | Robot state, then right-hand forces and torques | 61 | 31 |
| `bimanual` | Robot state for both hands, then right-hand and left-hand forces and torques | 122 | 62 |

The processor normalizes the current robot state and wrench readings using training quantiles, then concatenates them before tokenization. In a 62-dimensional policy, right-hand tasks use zeros for the normalized left-hand state and wrench readings. The [π0.5 sampler](../pi05/README.md#fine-tuning) also masks the left-arm actions.

Run these two-GPU examples from `dexjoco2/` with the datasets in the [training guide](../../README.md).

```bash
torchrun --standalone --nproc_per_node=2 -m tools.training.single_task.train \
  --config_path=tools/training/single_task/configs/pi05_wrench.json \
  --task childproof_bottle --control-mode single_right --policy.device=cuda \
  --dataset.video_backend=pyav --batch_size=1 --output_dir=outputs/bottle-pi05-wrench

torchrun --standalone --nproc_per_node=2 -m tools.training.multi_task.train \
  --config_path=tools/training/multi_task/configs/pi05_wrench.json \
  --policy.device=cuda --dataset.video_backend=pyav --batch_size=1 \
  --output_dir=outputs/joint-pi05-wrench
```

For single-task evaluation, pass `--tactile-modalities finger_wrench` when preparing the simulation service. Multi-task evaluation selects this modality automatically from the policy. By default, the policy predicts and executes 50 steps per call. Reduce `--policy.n_action_steps` to replan more frequently using tactile feedback.
