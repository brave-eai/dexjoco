# Multi-task training and evaluation

Run these commands from `dexjoco2/` in the [`lerobot` environment](../README.md#1-set-up-the-environments-and-policies). The example uses the [Diffusion Policy extra](../README.md#choose-a-policy) to train one policy on opening a bottle and driving a screw.

## Download and merge tasks

Choose the same [RGB videos](../README.md#select-rgb-videos) and tactile format for each task. Include `tactile` for ACT-Deform, Diffusion-Deform or π0.5-Deform. RGB downloads already include the forces and torques used by π0.5-Wrench.

Download only the tasks you are missing. If you already have both tasks, start with the merge command.

```bash
dexjoco2-download --repo-id DexJoCo/DexJoCo2-LeRobot \
  --tasks childproof_bottle power_screwdriving --modalities rgb tactile \
  --output datasets/lerobot

dexjoco2-merge \
  datasets/lerobot/childproof_bottle datasets/lerobot/power_screwdriving \
  --output datasets/lerobot/joint
```

Use a new output directory. `dexjoco2-merge` creates a small index with episode boundaries, source paths and combined training statistics. Training reads the original task files directly. Keep them available for training, resuming and evaluation. If you move or replace a task dataset, rebuild the index. Existing self-contained merges still work.

If one task stores deformation in millimeters and another uses grayscale videos, [convert both from Raw](../README.md#optional-conversion-from-raw) using the same format.

## Train a policy

```bash
dexjoco2-train-multi \
  --config_path=tools/training/multi_task/configs/diffusion.json \
  --dataset.root=datasets/lerobot/joint --output_dir=outputs/joint-diffusion
```

The policy uses 62 values each for state and action across all tasks. For right-hand tasks such as `power_screwdriving`, training ignores the left arm. See [camera and arm settings](../README.md#prepare-data-for-training) for each task type.

- **RGB selection.** To train on both renderings of every demonstration, download `rgb randomized` for every task before merging and pass [`--rgb-source full`](../README.md#select-rgb-videos) to the training command.
- **Task sampling.** The default `--task-sampling=balanced` draws the same number of samples per task each epoch, repeating frames for shorter tasks. Use `--task-sampling=frame` to sample by frame.
- **Multiple GPUs.** Replace `dexjoco2-train-multi` with `torchrun --standalone --nproc_per_node=4 -m tools.training.multi_task.train` for four GPUs. Set `--batch_size` per GPU.
- **Resuming.** Pass the [saved training configuration](../README.md#4-resume-training-and-run-standalone-evaluation). Keep the same sampling mode and, for balanced sampling, the same total batch size across GPUs.

## Evaluation

[Set `ISAAC_PYTHON`](../README.md#select-the-simulation-interpreter) and keep `lerobot` active. The multi-task commands start Isaac Sim and select tactile inputs from the policy.

To evaluate every 20,000 training steps, add these options to the training command. GPU 0 runs the policy. GPUs 1, 2 and 3 run six simulations in total, one task at a time.

```bash
--env_eval_freq=20000 --sim-python "$ISAAC_PYTHON" \
--sim-devices cuda:1,cuda:2,cuda:3 --ipc-dir /tmp/dexjoco-multi \
--policy.device=cuda:0 --eval.batch_size=6 --eval.n_episodes=50
```

To evaluate a checkpoint, list the tasks with `--eval-tasks`. If you omit it, evaluation uses the saved selection or all tasks by default. For legacy datasets whose recordings have moved, set `--replay-root` to the new parent directory containing one folder per task.

```bash
dexjoco2-eval-multi \
  --checkpoint outputs/joint-diffusion/checkpoints/last/pretrained_model \
  --eval-tasks childproof_bottle,power_screwdriving \
  --sim-python "$ISAAC_PYTHON" --sim-devices cuda:1,cuda:2,cuda:3 \
  --ipc-dir /tmp/dexjoco-multi --policy.device=cuda:0 \
  --eval.batch_size=6 --eval.n_episodes=50
```
