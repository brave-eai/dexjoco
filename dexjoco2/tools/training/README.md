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

### Lite and Raw

The existing [Raw dataset](../data/public_dataset/README.md) retains the original float32 deformation maps in millimetres, teleoperation inputs and replay data. Lite is a per-task LeRobot v3 training export. The converter defaults to `--format lite`. It reads `core`, `tactile` and the selected RGB packages by demonstration UUID and skips `teleop`. Use `--max-episodes 2` for a quick check of each task.

| Lite field | Storage |
| --- | --- |
| State and action | Bilateral 62D float32 vectors in Parquet |
| Fingertip wrench | One 5 × 6 float32 array per hand, with component statistics |
| Sensor timing | Float64 contact and tactile simulation times, frame-zero simulation time in the episode metadata, and 10 boolean freshness flags in right then left finger order |
| Deformation | Ten 240 × 240 grayscale MP4 streams, one per finger |
| RGB | Three standard views by default, AV1 (SVT-AV1), CRF 30, GOP 16 |
| Task and provenance | Language instruction from `metadata/tasks.json` when present, source IDs, calibration, episode outcomes, checksums and conversion report |
| Evaluation | One Core episode under `reset/<uuid>/` for each task exported from public packages |

Lite stores `observation.images.tactile_{side}_deform_{finger}`. The shared [TacMap transform](../../src/dexjoco2/sensors/tacmap_image.py) converts depth `d` in mm to `d / 0.005` below 0.5 mm and `100 + (d - 0.5) / 0.03` otherwise. It clamps to [0, 255], truncates to uint8 and applies a per-finger 9 × 9 Gaussian blur with σ = 1.5. Depths at and above 5.15 mm saturate before filtering. Use Raw for quantitative depth analysis.

The H.264 step preserves every filtered gray level. The writer uses libx264, QP 0, GOP 4, `veryfast`, `yuv420p` and explicit full range (`color_range=pc`). Y stores the original uint8 values and both chroma planes are 128. Some decoders label full-range output `yuvj420p`. The converter checks every final tactile frame's timestamp and Y bytes against the input gray levels, including across episode joins. The standard LeRobot video reader exposes three identical channels. Our training reader takes Y directly and keeps tactile data out of RGB augmentation.

To reproduce the older conversion, pass `--format legacy`. It keeps float32 maps in Parquet, detects available packages including teleop, permits Core-only exports and uses the previous RGB settings. The Raw recording format stays unchanged.

### Convert multiple tasks

Run the batch converter on an extracted public dataset. It runs one task at a time by default. Use `--jobs` to limit how many converter processes run at once. Each process needs memory for a full episode, so start with one and increase the limit if your machine has capacity.

```bash
python -m tools.training.batch_convert \
  --input-root datasets/dexjoco2-public-1800 --output datasets/lerobot \
  --tasks insert_usb cabinet_retrieval --rgb-source both --jobs 2
```

Omit `--tasks` or pass `--tasks all` to select all tasks present under `core/`. Each task writes to `<output>/<task>` and logs to `<output>/.logs/<task>.log`. The batch checks for existing output directories before starting. Select only missing tasks when rerunning. If a conversion fails, the other tasks continue and the batch exits with a nonzero status.

### Select RGB videos

Choose the RGB source independently at conversion, download and training time. Each step can select a subset of the available sources. The converter also accepts the original package names `rgb_standard` and `rgb_randomized`.

| RGB selection | Convert with `--rgb-source` | Download with `--modalities` | Train with `--rgb-source` |
| --- | --- | --- | --- |
| Standard only | `standard` | `rgb` | `standard` |
| Randomized only | `randomized` | `randomized` | `randomized` |
| Both | `both` | `rgb randomized` | `both` |

Lite conversion defaults to standard RGB. Legacy conversion detects the available packages. Both training entry points default to standard RGB when available and automatically use randomized RGB if it is the only installed source. Explicitly requesting an unavailable source raises an error.

Training with `--rgb-source both` chooses either source with equal probability per sample. All cameras and history frames in that sample use the same source. Both sets share states, actions and sensor readings, so the episode and frame counts stay unchanged. Held-out validation uses standard RGB in mixed mode and the selected source otherwise. Resume restores `training_state/rgb_source.txt` when present. Simulator evaluation continues to use live cameras.

A single-package conversion stores `observation.images.ego`, `observation.images.wrist_right` and `observation.images.wrist_left`. A dual-package conversion also stores the randomized views with a `randomized_` prefix. Selective downloads preserve these keys. The training reader maps the selected videos to the policy's usual camera names in either layout.

Lite stores black frames in restricted wrist streams, including their randomized counterparts. The camera keys, resolution, frame rate and timestamps stay aligned across tasks. The task's `provenance/conversion_report.json` lists replaced views in `black_cameras` when present. Source video hashes identify the original recordings. Use `checksums.json` to verify the exported files. Raw recordings and `--format legacy` keep the original views.

| Task | Ego | Right wrist | Left wrist | Supervised and executed hands |
|---|---|---|---|---|
| `single_right` | Recorded | Recorded | Black | Right |
| `cabinet_retrieval` | Recorded | Black | Black | Both |
| Other bimanual tasks | Recorded | Recorded | Recorded | Both |

Cabinet retrieval relies on touch to identify objects. Single-task policies use only ego RGB for Cabinet. Multi-task policies retain both black camera slots. The training reader also masks restricted views in older exports.

For right-hand tasks, use `--control-mode single_right` for a 31D policy. With a shared 62D policy the DexJoCo2 entry points zero the normalized left state, left tactile inputs and normalized left demonstration actions, and exclude left targets from the action loss. The simulator holds the initial left target. Stored states, actions and tactile measurements retain their bilateral layout. Other trainers must implement these masks using the task's `operation_mode`.

Rebuild existing merged datasets to distribute the new MP4 files. Regenerate evaluation configs for changed observation contracts. Checkpoint signatures prevent resuming or evaluating incompatible 62D policies trained before inactive-arm masking.

For complete local recordings, pass the directory containing the episode folders and omit `--rgb-source`. Keep the recordings accessible for evaluation. The portable reset fixture is generated for public-package inputs.

### Download selected Lite tasks and modalities

Run the following against a batch conversion directory to install a smaller local view.

```bash
python -m tools.data.download_lite --local datasets/lerobot \
  --tasks insert_usb cabinet_retrieval --modalities rgb tactile \
  --output datasets/selected
```

For a Lite repository on Hugging Face, replace `--local datasets/lerobot` with `--repo-id OWNER/LITE_REPO` and optionally `--revision REVISION`. The downloader pins one commit, reads each task's `checksums.json`, fetches only selected files, verifies SHA-256 and adjusts the LeRobot feature list, statistics and episode video references. Choose a new output task directory for each selection. The Raw dataset ID is for the [archive downloader](../data/public_dataset/README.md).

- `--modalities rgb tactile` is the default for ACT-Deform.
- `--modalities rgb` suffices for RGB policies and π0.5-Wrench. State, actions, wrenches, clocks, provenance and reset data accompany every selection.
- `--modalities randomized` downloads only randomized RGB and the shared data. Add `tactile` for ACT-Deform. Use `--modalities rgb randomized tactile` to install all streams. A tactile-only selection works for inspection.

For example, train ACT on randomized RGB alone from a local Lite release.

```bash
python -m tools.data.download_lite --local datasets/lerobot-lite \
  --tasks insert_usb --modalities randomized --output datasets/selected

python -m tools.training.single_task.train \
  --config_path=tools/training/single_task/configs/act.json \
  --task insert_usb --control-mode single_right --rgb-source randomized \
  --dataset.root=datasets/selected/insert_usb --output_dir=outputs/act-usb-randomized
```

### Prepare data for training

Pass the selected task directory as `--dataset.root`. Use the same modalities across all tasks before [merging](multi_task/README.md). The merger retains local reset fixtures and copies video shards without re-encoding. It rejects mixtures of legacy depth and Lite grayscale datasets.

Each `observation.finger_wrench.<side>` field stores a 5 × 6 array. Each row contains `Fx, Fy, Fz, Tx, Ty, Tz` for one finger, expressed in the local axes of the elastomer rigid body about its origin. Forces are in N and torques in N·m.

The ACT-Deform adapter presents each finger as `observation.tactile.<side>.<finger>`. New training infers the tactile encoding from the dataset. For Lite, it scales gray levels by 255. For legacy data, it scales millimetres by the configured physical range (15 mm by default). Isaac Sim applies the same transform as offline conversion for Lite policies. Resume and evaluation check the saved encoding. Keep the original dataset representation when reusing a checkpoint.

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
python -m pytest -q tests/test_training_lerobot.py tests/test_training_lite.py
```

The Lite suite covers all 256 gray levels, simulation parity, episode boundaries, selective installation and failed checksums. The training smoke test merges two temporary datasets with video and tactile data, trains ACT on CPU and resumes from the saved checkpoint. It runs offline without Isaac Sim.

Keep process-wide overrides in `common/lerobot_compat.py`. LeRobot 0.7.1 reads CLI options from `sys.argv` and looks up training, evaluation and writer functions on its own modules. Run each training job in its own process. When changing LeRobot versions, check these bindings, the projected metadata loader, the per-task split and the merge helpers against the new version. Run both suites and a live evaluation before deploying.
