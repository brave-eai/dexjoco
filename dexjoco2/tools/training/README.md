# Train and evaluate policies with DexJoCo2 LeRobot

[Set up LeRobot](#1-set-up-the-environments-and-policies) · [Download data](#download-lerobot-data) · [Train on one task](#3-train-on-a-single-task) · [Train on multiple tasks](multi_task/README.md) · [Evaluate in Isaac Sim](#connect-to-isaac-sim-for-online-evaluation)

Run commands from `dexjoco2/`. The examples train a Diffusion Policy to insert a USB drive.

## 1. Set up the environments and policies

For offline training, use the `lerobot` environment (Python 3.12). To [evaluate in Isaac Sim](#select-the-simulation-interpreter), also install the [simulation environment and assets](../../docs/installation.md#simulation-environment) (`dexjoco2`, Python 3.11).

### Create the training environment

```bash
conda create -n lerobot python=3.12 -y
conda activate lerobot
conda install -c conda-forge ffmpeg -y
python -m pip install --upgrade pip
export DEXJOCO_ROOT="$PWD"
nvidia-smi
```

Choose one PyTorch build for your NVIDIA driver. Run the remaining installation commands in the same terminal to keep the selected package versions.

**CUDA 13.2 build for driver 580.178.04**

```bash
export PIP_CONSTRAINT="$DEXJOCO_ROOT/tools/training/constraints-cu132.txt"
python -m pip install torch==2.15.0 torchvision==0.29.2 \
  --index-url https://download.pytorch.org/whl/cu132
```

**CUDA 13.0 build tested on the RTX 5080**

```bash
export PIP_CONSTRAINT="$DEXJOCO_ROOT/tools/training/constraints-cu130.txt"
python -m pip install torch==2.11.0 torchvision==0.26.0
```

**CUDA 12.6 build**

```bash
export PIP_CONSTRAINT="$DEXJOCO_ROOT/tools/training/constraints-cu126.txt"
python -m pip install torch==2.14.1+cu126 torchvision==0.29.1+cu126 \
  --index-url https://download.pytorch.org/whl/cu126
```

**Install the dependencies for training, conversion, and remote evaluation**

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torchcodec>=0.11.1,<0.18'
python -m pip install -e ./tools
```

If you already have a training environment, run just the second command to add the
[training commands](../../docs/README.md#training-and-evaluation). Check the installation with `dexjoco2-download --help`.

Use `--dataset.video_backend=pyav` to read videos with PyAV. If TorchCodec reports `jpeg12_write_raw_data` on Linux, switch to PyAV or prefix the training command with `LD_PRELOAD="$CONDA_PREFIX/lib/libjpeg.so.8"` in the active `lerobot` environment.

### Choose a policy

Install the extra for your policy in `lerobot`. The [single-task](single_task/configs/) and [multi-task](multi_task/configs/) presets use the same filenames. Pass the path to `--config_path` and override individual settings on the command line.

| Policy | Preset | Extra installation |
| --- | --- | --- |
| [ACT](policies/act/README.md) | `act.json` | None |
| [ACT with deformation maps](policies/act_deform/SOURCE.md) | `act_deform.json` | None |
| [Diffusion Policy](policies/diffusion/README.md) | `diffusion.json` | `python -m pip install "lerobot[diffusion]==0.7.1"` |
| [Diffusion with deformation maps](policies/diffusion_deform/SOURCE.md) | `diffusion_deform.json` | Same as Diffusion Policy |
| [GR00T N1.7](policies/gr00t/README.md) | `gr00t.json` | `python -m pip install "lerobot[groot]==0.7.1"` |
| [π0.5](policies/pi05/README.md) | `pi05.json` | `python -m pip install "lerobot[pi]==0.7.1"` |
| [π0.5 with deformation maps](policies/pi05_deform/README.md) | `pi05_deform.json` | Same as π0.5 |
| [π0.5 with fingertip forces and torques](policies/pi05_wrench/README.md) | `pi05_wrench.json` | Same as π0.5 |

To install all policy extras at once, run

```bash
python -m pip install "lerobot[diffusion,groot,pi]==0.7.1"
```

## 2. Get the dataset

<a id="download-selected-lite-tasks-and-modalities"></a>

### Download LeRobot data

In the [`lerobot` environment](#1-set-up-the-environments-and-policies), download the USB task from [DexJoCo2 LeRobot](https://huggingface.co/datasets/DexJoCo/DexJoCo2-LeRobot). The example saves 100 demonstrations and the data needed to reset the simulator in `datasets/lerobot/insert_usb/`.

Choose the videos for your policy before downloading. All selections include robot states, actions, fingertip forces and torques.

- For ACT, Diffusion, GR00T, π0.5 and π0.5-Wrench, choose standard RGB, randomized RGB or both.
- For ACT-Deform, Diffusion-Deform and π0.5-Deform, add `tactile` for fingertip deformation videos.

```bash
dexjoco2-download --repo-id DexJoCo/DexJoCo2-LeRobot \
  --tasks insert_usb --modalities rgb --output datasets/lerobot
```

List one or more [task IDs](../../src/dexjoco2/tasks/README.md) after `--tasks`. Each task needs a new output directory. To download a different set of videos for the same task, change `--output`.

| Videos | Download option | Approx. size for all 18 tasks |
| --- | --- | ---: |
| Standard RGB | `--modalities rgb` | 8.49 GB |
| Randomized RGB | `--modalities randomized` | 8.53 GB |
| Standard RGB and deformation maps (default) | `--modalities rgb tactile` | 11.53 GB |
| Randomized RGB and deformation maps | `--modalities randomized tactile` | 11.57 GB |
| Both RGB sets and deformation maps | `--modalities rgb randomized tactile` | 19.32 GB |

To repeat a download, pass the printed Hugging Face commit to `--revision`. For locally converted datasets, replace `--repo-id DexJoCo/DexJoCo2-LeRobot` with `--local datasets/lerobot-lite`.

If you have [Raw recordings](../data/public_dataset/README.md), see [conversion options](#optional-conversion-from-raw).

### Select RGB videos

| RGB selection | Convert with `--rgb-source` | Download with `--modalities` | Train with `--rgb-source` |
| --- | --- | --- | --- |
| Standard only | `standard` | `rgb` | `standard` |
| Randomized only | `randomized` | `randomized` | `randomized` |
| Randomly choose one rendering per sample | `both` | `rgb randomized` | `both` |
| Include both renderings of every demonstration | `both` | `rgb randomized` | `full` |

Training defaults to standard RGB when available. If you have both sets, choose how to use them with `--rgb-source` when starting single-task or multi-task training.

- `both` gives each training sample a 50% chance of using either rendering. All cameras and frames in the sample use the same rendering. The dataset size stays the same. Validation uses standard RGB.
- `full` counts each rendering as a separate episode. Across all 18 tasks, the 1,800 demonstrations yield 3,600 episodes before any validation split. Both renderings stay together in the training or validation split. The number of training steps stays the same.

Resuming training restores the saved RGB choice. Isaac Sim evaluation uses live cameras.

### Prepare data for training

Use `--dataset.root` to select a task directory. For [multi-task training](multi_task/README.md), download the same video types for every task before merging.

Choose `--control-mode` from the [task guide](../../src/dexjoco2/tasks/README.md). A single-task policy uses 31 values each for state and action in `single_right` mode or 62 in `bimanual` mode. Multi-task policies always use 62. On right-hand tasks, training ignores the left arm and the simulator holds it at its initial target.

In the published LeRobot videos, black wrist views are intentional. The same restrictions apply to standard and randomized RGB.

| Task | Ego | Right wrist | Left wrist | Active hands |
| --- | --- | --- | --- | --- |
| `single_right` tasks | Recorded | Recorded | Black | Right |
| `cabinet_retrieval` | Recorded | Black | Black | Both |
| Other bimanual tasks | Recorded | Recorded | Recorded | Both |

For `cabinet_retrieval`, the robot must identify objects by touch. Single-task policies use only the ego camera. Multi-task policies keep both wrist views black.

## 3. Train on a single task

The example uses the [Diffusion Policy extra](#choose-a-policy). Add `--dry-run` to check the dataset and input shapes before training.

```bash
task=insert_usb
dataset="datasets/lerobot/$task"
dexjoco2-train \
  --config_path=tools/training/single_task/configs/diffusion.json \
  --task "$task" --control-mode single_right --dataset.root="$dataset" \
  --output_dir="outputs/diffusion-$task"
```

To switch policies, change `--config_path` and choose a new `--output_dir`. The three Deform presets start with a randomly initialized tactile encoder. To start from [UniVTAC weights](https://huggingface.co/datasets/byml/UniVTAC/tree/main/checkpoints), add `--tactile-pretrained-checkpoint /path/to/encoder.pth` to a fresh run.

For legacy datasets with deformation maps in millimeters, allow extra time and disk space on the first run, even with `--dry-run`. The `TACTILE_CACHE` message shows how many frames are ready.

### Select the simulation interpreter

For evaluation, keep `lerobot` active. Set `ISAAC_PYTHON` to the interpreter in the [simulation environment](../../docs/installation.md#simulation-environment) in the terminal that will start Isaac Sim.

```bash
conda activate lerobot
ISAAC_PYTHON="$(conda run -n dexjoco2 python -c 'import sys; print(sys.executable)')"
```

For Docker, pass `--container` with the running container name. Set `ISAAC_PYTHON` to the interpreter inside it. Mount the project, replay data and the directory specified by `--ipc-dir` at the same absolute paths on both sides.

### Connect to Isaac Sim for online evaluation

For a single task, the simulation server runs Isaac Sim and sends observations to the policy. Run it in one terminal and train or evaluate the policy in another. For [multi-task evaluation](multi_task/README.md#evaluation), the evaluation command starts the simulators directly.

**Terminal 1 — Start the simulation server**

[Set `ISAAC_PYTHON`](#select-the-simulation-interpreter) first. The example runs six simulations across GPUs 1, 2 and 3, leaving GPU 0 for the policy. Adjust the device IDs to match the GPUs visible to each process.

The `dexjoco2-prepare-env` command writes a server configuration (`.yaml`) and a policy connection file (`.client.json`). Choose a new filename for each configuration. For tactile policies, add the matching option to `dexjoco2-prepare-env` before starting the server.

| Policy | Option for `dexjoco2-prepare-env` |
| --- | --- |
| ACT-Deform, Diffusion-Deform, π0.5-Deform | `--tactile-modalities deform_map` |
| π0.5-Wrench | `--tactile-modalities finger_wrench` |

```bash
task=insert_usb
dataset="datasets/lerobot/$task"
dexjoco2-prepare-env \
  --dataset-root "$dataset" --task "$task" --control-mode single_right \
  --dexjoco-root "$PWD" --sim-python "$ISAAC_PYTHON" \
  --sim-devices cuda:1,cuda:2,cuda:3 --max-envs 6 \
  --ipc-dir /tmp/dexjoco-single --output "outputs/env/$task.yaml"
dexjoco2-serve --config_path="outputs/env/$task.yaml"
```

If you moved the original recordings used by a legacy dataset, pass their new task directory to `dexjoco2-prepare-env` with `--source-root`.

**Terminal 2 — Train with evaluation**

From `dexjoco2/`, start a new training run with evaluation every 20,000 steps. To test an existing checkpoint, go to [standalone evaluation](#4-resume-training-and-run-standalone-evaluation).

```bash
conda activate lerobot
task=insert_usb
dexjoco2-train \
  --config_path=tools/training/single_task/configs/diffusion.json \
  --task "$task" --control-mode single_right --dataset.root="datasets/lerobot/$task" \
  --output_dir="outputs/diffusion-$task-online" \
  --env-config="outputs/env/$task.client.json" --env_eval_freq=20000 \
  --policy.device=cuda:0 --eval.batch_size=6 --eval.n_episodes=50
```

## 4. Resume training and run standalone evaluation

To resume training, set `--config_path` to the checkpoint's `pretrained_model/train_config.json` and add `--resume=true`. Use `--steps` to set the total step count. Keep the same task, control mode, RGB selection and tactile format.

To evaluate the [offline run](#3-train-on-a-single-task), keep the [simulation server](#connect-to-isaac-sim-for-online-evaluation) running and use the second terminal. For the online run, change the checkpoint directory to `outputs/diffusion-insert_usb-online/checkpoints/last/pretrained_model`.

```bash
conda activate lerobot
task=insert_usb
dexjoco2-eval \
  --task "$task" --control-mode single_right --env-config "outputs/env/$task.client.json" \
  --checkpoint "outputs/diffusion-$task/checkpoints/last/pretrained_model" \
  --policy.device=cuda:0 --eval.batch_size=6 --eval.n_episodes=50
```

Evaluation writes `eval_info.json` and a separate file for each round, such as `remote_eval/eval_0001.json`. Use `--save-episodes N` to set the number of episodes recorded per task. For short runs, use `--eval.max_episode_steps` to cap episode length. Reports for capped runs carry the `smoke_test` label.

<details>
<summary>Using older checkpoints and datasets</summary>

Check `pretrained_model/integration.json` for the control mode and tactile inputs. Older ACT checkpoints named `act_tac`, `act-tac` or `act_univtac` load as `act_deform`. Older `pi05_tactile` checkpoints load as `pi05_wrench`.

If camera restrictions have changed, regenerate the simulation configuration. Older 62-dimensional checkpoints that lack the inactive-arm mask can be incompatible with current training and evaluation.

</details>

## Dataset reference

<a id="2-convert-the-dataset"></a>

### Lite and Raw

The published LeRobot dataset uses the Lite format. Each finger has a 240 × 240 grayscale video showing deformation. To measure the original depth in millimeters or work with glove and tracker inputs, use [DexJoCo2 Raw](../data/public_dataset/README.md).

| Lite data | Contents |
| --- | --- |
| State and action | 62 values each, covering both arms and hands |
| Fingertip forces and torques | Five rows per hand, each with `Fx, Fy, Fz` in N and `Tx, Ty, Tz` in N·m in the fingertip's local frame |
| Timing | Contact and deformation sample times and a freshness flag per fingertip |
| Videos | Three camera views per RGB set and ten fingertip videos |
| Evaluation | One episode under `reset/<uuid>/` per task converted from public packages |

<details>
<summary>How deformation depths map to grayscale</summary>

For depth `d` in millimeters, the [TacMap transform](../dexjoco2_common/tacmap_image.py) uses `d / 0.005` below 0.5 mm and `100 + (d - 0.5) / 0.03` otherwise. It clips the result to [0, 255], truncates to uint8 and applies a 9 × 9 Gaussian blur with σ = 1.5 per finger. Depths at or above 5.15 mm saturate before filtering.

The lossless H.264 videos preserve these filtered gray levels. The Deform policies normalize gray levels by 255 and legacy depths by the configured depth range (15 mm by default). Use the same encoding for training, resuming and evaluation.

</details>

### Optional conversion from Raw

To customize a LeRobot export, [download Raw packages](../data/public_dataset/README.md#select-tasks-and-packages) in Python 3.11. The default Lite conversion needs `core`, `tactile` and `rgb_standard`. Point `--input-root` at the download directory and choose a new output directory. Use `--max-episodes 2` to try a small conversion.

```bash
conda activate lerobot
dexjoco2-convert \
  --task insert_usb --input-root data/dexjoco2 \
  --output datasets/lerobot/insert_usb
```

- To keep float32 deformation maps in Parquet or convert only `core`, pass `--format legacy`. Legacy conversion detects available packages.
- For complete local recordings, point `--input-root` at the directory containing the episodes and omit `--rgb-source`. Keep those recordings available for evaluation.
- If conversion reports a [missing or unreadable chunk](../../docs/data-format.md#integrity-checks), restore the affected episode from the original recording or archive and retry.

### Convert multiple tasks

The example below uses both RGB sets, so each task needs `rgb_standard` and `rgb_randomized` as well as `core` and `tactile`. Use `--jobs` to set the number of simultaneous conversions. Each needs memory for a full episode. The default is one at a time.

```bash
dexjoco2-convert-batch \
  --input-root data/full --output datasets/lerobot-lite \
  --tasks insert_usb cabinet_retrieval --rgb-source both --jobs 2
```

Omit `--tasks` to convert all tasks under `core/`. Each task writes to `<output>/<task>` and logs to `<output>/.logs/<task>.log`. If a task fails, the others continue. On retry, select only tasks that have no output directory.

<a id="5-regression-tests-and-lerobot-upgrades"></a>

## Regression tests and LeRobot upgrades

Run the [CPU tests](../../docs/installation.md#run-the-tests) in the Python 3.11 environment. For the training tests, install pytest in the Python 3.12 `lerobot` environment and run

```bash
conda activate lerobot
python -m pytest -q tests/test_training_lerobot.py tests/test_training_lite.py tests/test_pi05_deform.py
```

These tests cover dataset selection, tactile encoding, training and checkpoint recovery. When upgrading LeRobot, check [compatibility with the training scripts](common/lerobot_compat.py) and run a live evaluation as well.
