# π0.5 with single-frame fingertip forces and torques

This policy uses the [DexJoCo1 training method for π0.5](../pi05/README.md). Training reads `observation.finger_wrench.<side>` from the same row as the current robot state. Evaluation reads the observation with the same name from Isaac Sim. The finger order for each hand is thumb, index, middle, ring, and pinky. Each finger provides Fx, Fy, Fz in N and Tx, Ty, Tz in N·m, expressed in the local frame of the elastomer.

| Control mode | State components in input order | State dimensions | Action dimensions used |
| --- | --- | --- | --- |
| `single_right` or `single_left` | Robot state, then the selected hand's forces and torques | 61 | 31 |
| `bimanual` | Robot state for both hands, then right-hand and left-hand forces and torques | 122 | 62 |

The dataset and checkpoint input schemas retain the original 31- or 62-dimensional robot state and a separate 5 × 6 sensor field for each hand. The processor normalizes each dimension using quantiles from the training rows, concatenates the inputs, and passes the result to π0.5 for state discretization and tokenization.

The policy uses only the current frame, with no deformation map encoder or history stacking. Missing fields, mismatched hands, invalid shapes, or invalid values raise an error. This experiment covers single-frame inputs only and omits the rest of the T-Rex architecture.

Run these two-GPU examples from the repository root using the dataset paths in the [training guide](../../README.md).

```bash
torchrun --standalone --nproc_per_node=2 -m tools.training.single_task.train \
  --config_path=tools/training/single_task/configs/pi05_tactile.json \
  --task childproof_bottle --control-mode single_right --policy.device=cuda \
  --dataset.video_backend=pyav --batch_size=1 --output_dir=outputs/bottle-pi05-tactile

torchrun --standalone --nproc_per_node=2 -m tools.training.multi_task.train \
  --config_path=tools/training/multi_task/configs/pi05_tactile.json \
  --policy.device=cuda --dataset.video_backend=pyav --batch_size=1 \
  --output_dir=outputs/joint-pi05-tactile
```

For single-task evaluation, pass `--tactile-modalities finger_wrench` when preparing the simulation service. Multi-task evaluation selects this modality automatically from the policy. By default, the policy predicts and executes 50 steps per call. Reduce `--policy.n_action_steps` to replan more frequently using tactile feedback.
