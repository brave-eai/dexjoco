# Multi-task training and evaluation

Use the [LeRobot environment](../README.md#1-set-up-the-environments-and-policies) and [download the tasks](../README.md#download-lerobot-data) before merging. Skip the download command if the task directories already exist. Select matching RGB and tactile streams across tasks. Include deformation maps for ACT-Deform, Diffusion-Deform and π0.5-Deform. RGB-only LeRobot downloads retain both hands' wrench fields and their statistics.

The merge copies video shards unchanged and rejects mixed tactile encodings. `sources.json` records task conventions and points to the copied Lite reset fixtures or the original legacy replay paths.

```bash
python -m tools.data.download_lite --repo-id DexJoCo/DexJoCo2-LeRobot \
  --tasks childproof_bottle power_screwdriving --modalities rgb tactile \
  --output datasets/lerobot

python -m tools.training.multi_task.merge_dataset \
  datasets/lerobot/childproof_bottle datasets/lerobot/power_screwdriving \
  --output datasets/lerobot/joint

python -m tools.training.multi_task.train \
  --config_path=tools/training/multi_task/configs/diffusion.json \
  --dataset.root=datasets/lerobot/joint --output_dir=outputs/joint-diffusion
```

Use the same [RGB selection](../README.md#select-rgb-videos) and camera keys for every task before merging. Randomized-only downloads work directly. If both sets are installed, pass `--rgb-source randomized` to train on randomized RGB alone or `--rgb-source both` to sample either source with equal probability per example. This leaves the task sampling weights unchanged.

For older datasets missing required tactile inputs, rebuild from the corresponding single-task datasets. The merge processes Parquet files in batches. Training reads the tactile inputs declared by the policy. LeRobot provides the samples, sampling logic, and time windows.

The [camera and arm rules](../README.md#lite-and-raw) apply per episode. Training uses the source episode ranges in `sources.json`. Evaluation uses the task ID. Single-right episodes keep the shared 62D shape and skip left tactile frame reads. ACT, ACT-Deform, Diffusion and π0.5 average action losses over valid time steps and active dimensions per sample. GR00T uses its native action mask with the left dimensions disabled. The saved preprocessor applies the state mask before π0.5 tokenization.

For legacy merges that predate arm masking and RGB source selection, keep the original single-task `provenance/conversion_report.json` files at the locations recorded in `sources.json`. The reader checks the task and episode order before recovering the operation mode. If moving the datasets, merge again with the current tool to record the restrictions in the new manifest.

The default `--task-sampling=balanced` gives each task the same number of samples per epoch. Select `--task-sampling=frame` to use LeRobot's frame-based sampling. When resuming with balanced sampling, keep the original global batch size.

To train on four GPUs, start the training command with `torchrun --standalone --nproc_per_node=4 -m tools.training.multi_task.train`. The `--batch_size` option sets the batch size per GPU.

## Evaluation

Keep `lerobot` active and [set `ISAAC_PYTHON`](../README.md#select-the-simulation-interpreter) to the Python interpreter in `dexjoco2`. For Docker, pass `--container` and use the interpreter path inside the container.

Add the following options to evaluate during training. The main process runs inference on its own device. In this example, three simulation GPUs run six environments in total. Tasks are evaluated one at a time.

```bash
--env_eval_freq=20000 --sim-python "$ISAAC_PYTHON" \
--sim-devices cuda:1,cuda:2,cuda:3 --ipc-dir /tmp/dexjoco-multi \
--policy.device=cuda:0 --eval.batch_size=6 --eval.n_episodes=50
```

For standalone evaluation, you can select a subset of tasks. Set `--replay-root` to the directory containing the original replay data in one subdirectory per task. Standalone evaluation defaults to the simulation options saved during training.

```bash
python -m tools.training.multi_task.evaluate \
  --checkpoint outputs/joint-diffusion/checkpoints/last/pretrained_model \
  --eval-tasks childproof_bottle,power_screwdriving \
  --sim-python "$ISAAC_PYTHON" --sim-devices cuda:1,cuda:2,cuda:3 \
  --ipc-dir /tmp/dexjoco-multi --policy.device=cuda:0 \
  --eval.batch_size=6 --eval.n_episodes=50
```

[`act_deform.json`](../policies/act_deform/SOURCE.md), [`diffusion_deform.json`](../policies/diffusion_deform/SOURCE.md) and [`pi05_deform.json`](../policies/pi05_deform/README.md) use deformation maps from both hands. Fresh runs initialize tactile encoders randomly by default. Pass `--tactile-pretrained-checkpoint` to initialize the selected encoder from a checkpoint. All three [π0.5 presets](../policies/pi05/README.md) use LoRA. Choose `pi05.json` for RGB and state alone, `pi05_deform.json` for ten fingertip deformation maps, or `pi05_wrench.json` for fingertip forces and torques. To resume training, pass `--config_path=<pretrained_model>/train_config.json --resume=true`.
