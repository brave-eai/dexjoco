# LeRobot data conversion, training, and evaluation in Isaac Sim

Run the commands below from the DexJoCo2 repository root. Single-task training and evaluation support `--control-mode single_right` (31 dimensions each for state and action) and `--control-mode bimanual` (62 dimensions each). Multi-task training always uses the 62-dimensional representation. During evaluation of a right-hand task, the simulator holds the left hand at its initial target.

| Directory | Purpose |
| --- | --- |
| `single_task/` | Entry points for single-task training and standalone evaluation |
| `multi_task/` | Dataset merging, balanced sampling, multi-task training, and evaluation |
| `policies/` | Dependencies, weights, and adapters for ACT, ACT-Deform, Diffusion, π0.5, and GR00T |
| `common/` | LeRobot dataset views, coordinate transforms, training, checkpoints, and evaluation |
| `common/sim/` | Simulation configuration, EnvHub connections, and Isaac Sim worker startup |

Both `configs/` directories contain LeRobot training configurations in JSON. They specify the dataset root and repository ID, policy parameters, evaluation frequency, and batch size. Load a file with `--config_path` and override individual fields on the command line. For single-task training, pass the task name and control mode to the training entry point. The single-task simulation service uses a separate YAML file and a matching client JSON file.

## 1. Set up the environments and policies

Use two Conda environments. Run data conversion, training, policy inference, and the LeRobot environment server in `lerobot` (Python 3.12). The server launches Isaac Sim workers with the [`dexjoco2` environment](../../docs/installation.md#conda) (Python 3.11). Offline training only needs `lerobot`.

If both environments are installed, run `conda activate lerobot` and go to [dataset conversion](#2-convert-the-dataset) or [select the simulation interpreter](#select-the-simulation-interpreter) for evaluation.

**Create the training environment and install LeRobot 0.7.1**

Run these commands from the DexJoCo2 repository root. DexJoCo2 registers ACT-Deform directly with the official PyPI release, so you can use it without downloading or modifying the LeRobot source.

```bash
conda create -n lerobot python=3.12 -y
conda activate lerobot
conda install -c conda-forge ffmpeg -y
python -m pip install --upgrade pip
export DEXJOCO_ROOT="$PWD"
nvidia-smi
```

Choose one PyTorch build that matches your server's NVIDIA driver. Keep `PIP_CONSTRAINT` set while installing the dependencies and policy extras below.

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
python -m pip install -r tools/training/requirements.txt
```

Use `--dataset.video_backend=pyav` to select PyAV explicitly. LeRobot also depends on TorchCodec. The CPU build above avoids installing a second CUDA runtime.

On Linux, TorchVision 0.26 can load its bundled JPEG library before FFmpeg. If TorchCodec reports `jpeg12_write_raw_data`, use PyAV or prefix the training command with `LD_PRELOAD="$CONDA_PREFIX/lib/libjpeg.so.8"` in the active `lerobot` environment. This selects Conda's JPEG library for that command.

**Install the extras for your policy**

The [single-task](single_task/configs/) and [multi-task](multi_task/configs/) presets share the same filenames. A suffix identifies the tactile input. Presets without a suffix use RGB and robot state only. Use the filename with `--config_path`. LeRobot uses the registered `policy.type` to load checkpoints.

| Policy | Preset | LeRobot `policy.type` | Installation |
| --- | --- | --- | --- |
| ACT | `act.json` | `act` | No extra package required |
| [ACT with deformation maps](policies/act_deform/SOURCE.md) | `act_deform.json` | `act_deform` | No extra package required |
| Diffusion Policy / DP | `diffusion.json` | `diffusion` | `python -m pip install "lerobot[diffusion]==0.7.1"` |
| GR00T N1.7 | `gr00t.json` | `groot` | `python -m pip install "lerobot[groot]==0.7.1"` |
| π0.5 DexJoCo1 LoRA | `pi05.json` | `pi05_dex` | `python -m pip install "lerobot[pi]==0.7.1"` |
| [π0.5 with fingertip forces and torques](policies/pi05_wrench/README.md) | `pi05_wrench.json` | `pi05_wrench` | Same as π0.5 DexJoCo1 LoRA |

Each preset uses the name of its directory under `policies/`. Two LeRobot types differ from the directory name. LeRobot registers GR00T as `groot` and reserves `pi05` for its native model, so DexJoCo1 LoRA uses `pi05_dex`.

Training and evaluation accept older checkpoints with `act_tac`, `act-tac`, `act_univtac` or `pi05_tactile`. New checkpoints use `act_deform` or `pi05_wrench` for these policies.

To install all policy extras together, run the following command.

```bash
python -m pip install "lerobot[training,remote,av-dep,scipy-dep,diffusion,groot,pi]==0.7.1" 'zarr>=3,<4'
```

See the [ACT-Deform](policies/act_deform/SOURCE.md) and [π0.5](policies/pi05/README.md) guides for setup and weight options.

### Select the simulation interpreter

For local single-task or multi-task evaluation, run these commands in each new shell that prepares or launches simulation workers.

```bash
conda activate lerobot
ISAAC_PYTHON="$(conda run -n dexjoco2 python -c 'import sys; print(sys.executable)')"
```

Pass `--sim-python "$ISAAC_PYTHON"` as shown below. For Docker, set `ISAAC_PYTHON` to the interpreter path inside the container and mount the project, replay data, and IPC directory at the same absolute paths inside and outside the container.

## 2. Convert the dataset

```bash
python -m tools.training.dexjoco2lerobot \
  --task childproof_bottle --input-root datasets/dexjoco2-public-1800 \
  --output datasets/lerobot/childproof_bottle
```

For the public release, point `--input-root` at the extracted dataset root and select one task with `--task`. Choose a new output directory. The converter reads the packages directly, so you can skip `assemble_tactile.py`.

The converter checks the [dense Zarr v2 storage](../../docs/data-format.md#integrity-checks) of each array it uses before reading it. A missing or empty chunk stops conversion and reports the chunk path and affected rows for frame data. Stored zeros are valid. Restore the affected episode from the original recording or verified archive before retrying. The converter writes to a temporary directory alongside the requested output and publishes the dataset only after validation succeeds.

**Only `core` is required for conversion.** The command above detects the other packages for the selected task. It matches episodes by task name and demonstration UUID. A package with no episodes for that task is skipped. If a selected package is missing any demonstration listed in `core`, conversion stops and reports the missing data. Check `source_packages` in `provenance/conversion_report.json` to see which packages were included.

| Extracted package | Data stored in LeRobot |
| --- | --- |
| `core` (required) | Bilateral state and action vectors (62 dimensions each) and fingertip forces and torques for both hands |
| `tactile` | Ten deformation maps per frame, one per finger |
| `teleop` | Glove poses, glove validity flags, and Vive poses under `observation.teleop.*`. Missing poses retain their NaN values. |
| `rgb_standard` | Standard ego and wrist videos |
| `rgb_randomized` | Randomized ego and wrist videos |

### Convert multiple tasks

Run the batch converter on an extracted public dataset. It runs one task at a time by default. Use `--jobs` to limit how many converter processes run at once. Each process needs memory for a full episode, so start with one and increase the limit if your machine has capacity.

```bash
python -m tools.training.batch_convert \
  --input-root datasets/dexjoco2-public-1800 --output datasets/lerobot \
  --tasks insert_usb cabinet_retrieval --rgb-source both --jobs 2
```

Omit `--tasks` or pass `--tasks all` to select all tasks present under `core/`. Each task writes to `<output>/<task>` and logs to `<output>/.logs/<task>.log`. The batch checks for existing output directories before starting. Select only missing tasks when rerunning. If a conversion fails, the other tasks continue and the batch exits with a nonzero status.

### Select RGB videos

Omit `--rgb-source` for automatic detection. Set it explicitly to require the selected package or packages. This option only affects video selection.

| `--rgb-source` | RGB packages included | Videos per episode |
| --- | --- | --- |
| Omitted (default) | All available for the task | 0, 3, or 6 |
| `rgb_standard` | Standard only | 3 |
| `rgb_randomized` | Randomized only | 3 |
| `both` | Standard and randomized | 6 |

When both packages are present, the default command keeps both sets in the same episode. For example, 100 demonstrations still produce 100 episodes with unchanged frame counts. Each frame has one set of states, actions, and sensor readings.

A single RGB package uses `observation.images.ego`, `observation.images.wrist_right`, and `observation.images.wrist_left`. With both packages, these keys hold the standard views. The randomized views use `observation.images.randomized_ego`, `observation.images.randomized_wrist_right`, and `observation.images.randomized_wrist_left`. The training scripts select the standard views for the active control mode. A generic LeRobot reader can see all six views.

**Cabinet retrieval relies on touch to identify objects.** For `cabinet_retrieval`, single-task training and evaluation expose only the ego image. Multi-task policies keep the shared camera layout and receive black frames for both wrists on cabinet episodes. The recordings and converted videos retain the original views. Use the DexJoCo2 entry points to enforce these restrictions.

Existing converted datasets and merged datasets with intact source manifests can be reused. Regenerate single-task cabinet evaluation configs and retrain policies that previously had access to cabinet wrist images. The changed camera contract prevents resuming or evaluating those checkpoints.

For older datasets with complete episodes, pass the task directory containing the episode folders and omit `--rgb-source`.

### Prepare data for training

The training scripts require RGB views even though conversion can run without video. For standard-view training, include `rgb_standard`. The `act_deform` policy reads deformation maps from `tactile`. The `pi05_wrench` policy reads fingertip forces and torques from `core`.

- **Merging tasks locally.** Include `tactile` and use matching feature sets across tasks. Download all video streams declared in each input dataset, including any randomized views.
- **Training on an already converted or merged dataset.** If both RGB sets were stored, you can skip `videos/observation.images.randomized_*/`. Keep `meta/`, `data/`, the standard video directories, and either `provenance/` for a single task or `sources.json` for a merged dataset. State, actions, and sensor readings share the same Parquet files.

Each `observation.finger_wrench.<side>` field stores a 5 × 6 array. Each row contains `Fx, Fy, Fz, Tx, Ty, Tz` for one finger, expressed in the local axes of the elastomer rigid body about its origin. Forces are in N and torques in N·m. When `tactile` is present, each `observation.tactile.<side>.<finger>` field stores a 240 × 240 deformation map in millimeters.

The converter preserves the original float32 depth values and omits per-pixel normalization statistics. ACT-Deform scales depth by a fixed physical range. Fingertip force and torque statistics are still recorded for each component.

Each policy declares the tactile inputs it needs. `act_deform.json` uses `deform_map` and `pi05_wrench.json` uses `finger_wrench`. To add a tactile policy, declare `tactile_modalities` in its configuration class and implement the input processing. Training and evaluation select fields by control mode and modality. Checkpoints include the resolved configuration.

Vision policies read state, actions, and RGB. Policies that use fingertip wrenches read the corresponding LeRobot Parquet columns directly. Deformation maps use a frame cache keyed by the source dataset. [Multi-task training](multi_task/README.md) reads all inputs from the merged LeRobot dataset.

## 3. Train on a single task

```bash
task=childproof_bottle
dataset="datasets/lerobot/$task"
python -m tools.training.single_task.train \
  --config_path=tools/training/single_task/configs/diffusion.json \
  --task "$task" --control-mode single_right --dataset.root="$dataset" \
  --output_dir="outputs/diffusion-$task"
```

Switch policies by changing the configuration file. Use `--dry-run` to check the selected dataset view and input shapes. The GR00T configuration supports continued training. See the guides for [ACT](policies/act/README.md), [Diffusion](policies/diffusion/README.md), and [GR00T](policies/gr00t/README.md).

### Connect to Isaac Sim for online evaluation

Generate the service YAML and client JSON in the training environment. This example uses GPU 0 for inference and GPUs 1, 2, and 3 for simulation. With a global `eval.batch_size=6`, each simulation GPU runs two workers. If you change the batch size, workers are assigned to the listed devices in round-robin order. GPU indices refer to the CUDA devices visible to each process.

```bash
python -m tools.training.common.sim.prepare \
  --dataset-root "$dataset" --task "$task" --control-mode single_right \
  --dexjoco-root "$PWD" --sim-python "$ISAAC_PYTHON" \
  --sim-devices cuda:1,cuda:2,cuda:3 --max-envs 6 \
  --ipc-dir /tmp/dexjoco-single --output "outputs/env/$task.yaml"
python -m tools.training.common.sim.serve --config_path="outputs/env/$task.yaml"
```

If you move the original replay data, pass `--source-root` to `prepare` with the path to the task's replay directory. Use `--tactile-modalities deform_map` for `act_deform.json` or `--tactile-modalities finger_wrench` for `pi05_wrench.json`. Pass both values if the policy uses both signals. The service and policy must declare the same modalities.

Once the service is running, append the following options to the training command. Set `env_eval_freq=0` to disable simulation evaluation.

```bash
--env-config="outputs/env/$task.client.json" --env_eval_freq=20000 \
--policy.device=cuda:0 --eval.batch_size=6 --eval.n_episodes=50
```

## 4. Resume training and run standalone evaluation

To resume, run the training entry point with `--config_path=<pretrained_model>/train_config.json --resume=true --steps=100000`. The `steps` value specifies the total number of training steps. For a single task, keep the same `--task` and `--control-mode`. ACT-Deform checkpoints that include a tactile encoder restore its trained weights.

To evaluate a saved checkpoint, run the following command.

```bash
python -m tools.training.single_task.evaluate \
  --task "$task" --control-mode single_right --env-config "outputs/env/$task.client.json" \
  --checkpoint "outputs/diffusion-$task/checkpoints/last/pretrained_model" \
  --policy.device=cuda:0 --eval.batch_size=6 --eval.n_episodes=50
```

The file `pretrained_model/integration.json` records the control mode, dataset conventions, and tactile features. Evaluation writes `eval_info.json` and a separate file for each round, such as `remote_eval/eval_0001.json`. Use `--save-episodes N` to set the number of episodes recorded per task. For short runs, use `--eval.max_episode_steps` to cap episode length. Reports for capped runs carry the `smoke_test` label.

## 5. Regression tests and LeRobot upgrades

Run the offline suite from the DexJoCo2 root in the Python 3.11 DexJoCo2 test environment.

```bash
PYTHONPATH=src python -m pytest -q
```

The training smoke test is skipped when LeRobot is absent. Run it separately in the Python 3.12 training environment with LeRobot 0.7.1 and pytest installed.

```bash
python -m pytest -q tests/test_training_lerobot.py
```

The smoke test merges two temporary datasets with video and tactile data, trains ACT on CPU and resumes from the saved checkpoint. It runs offline without Isaac Sim.

Keep process-wide overrides in `common/lerobot_compat.py`. LeRobot 0.7.1 reads CLI options from `sys.argv` and looks up training, evaluation and writer functions on its own modules. Run each training job in its own process. When changing LeRobot versions, check these bindings, the projected metadata loader, the per-task split and the merge helpers against the new version. Run both suites and a live evaluation before deploying.
