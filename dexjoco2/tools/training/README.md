# LeRobot data conversion, training, and evaluation in Isaac Sim

Run the commands below from the DexJoCo2 repository root. For single-task training, use `--control-mode` to select the right hand, the left hand, or both hands. State and action vectors each have 31 dimensions for one hand and 62 for both. Multi-task training always uses the 62-dimensional representation. During evaluation of a single-hand task, the simulator holds the other hand at its initial target.

| Directory | Purpose |
| --- | --- |
| `single_task/` | Entry points for single-task training and standalone evaluation |
| `multi_task/` | Dataset merging, balanced sampling, multi-task training, and evaluation |
| `policies/` | Dependencies, weights, and adapters for ACT, ACT-TAC, Diffusion, π0.5, and GR00T |
| `common/` | LeRobot dataset views, coordinate transforms, training, checkpoints, and evaluation |
| `common/sim/` | Simulation configuration, EnvHub connections, and Isaac Sim worker startup |

Both `configs/` directories contain LeRobot training configurations in JSON. They specify the dataset root and repository ID, policy parameters, evaluation frequency, and batch size. Load a file with `--config_path` and override individual fields on the command line. For single-task training, pass the task name and control mode to the training entry point. The single-task simulation service uses a separate YAML file and a matching client JSON file.

## 1. Set up the environments and policies

Use separate environments for training and simulation. Install the policy, conversion, and training dependencies in `lerobot` and run Isaac Sim in `dexisaac`. Skip the setup steps below if you already have a working `lerobot` environment.

**Create the training environment and install LeRobot 0.7.1**

Run these commands from the DexJoCo2 repository root. DexJoCo2 registers ACT-TAC directly with the official PyPI release, so you can use it without downloading or modifying the LeRobot source.

```bash
conda create -n lerobot python=3.12 -y
conda activate lerobot
conda install -c conda-forge ffmpeg -y
python -m pip install --upgrade pip
export DEXJOCO_ROOT="$PWD"
nvidia-smi
```

Choose the PyTorch build that matches your server's NVIDIA driver.

**CUDA 13.2 build for driver 580.178.04**

```bash
export PIP_CONSTRAINT="$DEXJOCO_ROOT/tools/training/constraints-cu132.txt"
python -m pip install torch==2.15.0 torchvision==0.29.2 \
  --index-url https://download.pytorch.org/whl/cu132
```

**CUDA 12.6 build**

```bash
export PIP_CONSTRAINT="$DEXJOCO_ROOT/tools/training/constraints-cu126.txt"
python -m pip install torch==2.14.1+cu126 torchvision==0.29.1+cu126 \
  --index-url https://download.pytorch.org/whl/cu126
```


**Install the dependencies for training, conversion, and remote evaluation**

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torchcodec>=0.12,<0.18'
python -m pip install -r tools/training/requirements.txt
```

Use `--dataset.video_backend=pyav` to select PyAV explicitly. LeRobot also depends on TorchCodec. The CPU build above avoids installing a second CUDA runtime.

**Install the extras for your policy**

| Policy | Installation | Training option or configuration |
| --- | --- | --- |
| ACT | No extra package required | `--policy.type=act` |
| Diffusion Policy / DP | `python -m pip install "lerobot[diffusion]==0.7.1"` | `--policy.type=diffusion` |
| GR00T N1.7 | `python -m pip install "lerobot[groot]==0.7.1"` | `--policy.type=groot` |
| π0.5 DexJoCo1 LoRA | `python -m pip install "lerobot[pi]==0.7.1"` | `pi05_dex.json` |
| [π0.5 with fingertip forces and torques](policies/pi05_tactile/README.md) | Same as π0.5 DexJoCo1 LoRA | `pi05_tactile.json` |
| ACT-TAC (tactile depth) | Uses the built-in tactile encoder. No extra package required. | `--policy.type=act_tac` |

To install all policy extras together, run the following command.

```bash
python -m pip install "lerobot[training,remote,av-dep,scipy-dep,diffusion,groot,pi]==0.7.1" 'zarr>=3,<4'
```

See the [ACT-TAC](policies/act_tac/SOURCE.md) and [π0.5](policies/pi05/README.md) guides for setup and weight options. Run Isaac Sim with a separate Python interpreter that supports DexJoCo2 replay. If you use Docker, mount the project, replay data, and IPC directory at the same absolute paths inside and outside the container.

## 2. Convert the dataset

```bash
python -m tools.training.dexjoco2lerobot \
  --task childproof_bottle --input-root datasets/dexjoco2-public-1800 \
  --output datasets/lerobot/childproof_bottle
```

For the public release, set `--input-root` to the top-level directory of the extracted dataset and select one task per run with `--task`. The converter matches `core`, `tactile`, and the selected RGB packages by task name and demonstration UUID. You can skip `assemble_tactile.py`. For older datasets with complete episodes, pass the task directory containing the episode folders and omit `--rgb-source`. Choose an output directory that does not yet exist.

| `--rgb-source` | Required RGB packages | Videos stored per episode | Views used by this project's training scripts |
| --- | --- | --- | --- |
| `rgb_standard` (default) | `rgb_standard` | 3 | Standard |
| `rgb_randomized` | `rgb_randomized` | 3 | Randomized |
| `both` | `rgb_standard` and `rgb_randomized` | 6 | Standard |

Add `--rgb-source both` to the conversion command to keep both video sets in each episode. For example, 100 demonstrations still produce 100 episodes with the same frame counts. Each frame has one set of states, actions, and tactile readings. Standard videos keep the keys `observation.images.ego`, `observation.images.wrist_right`, and `observation.images.wrist_left`. The extra keys are `observation.images.randomized_ego`, `observation.images.randomized_wrist_right`, and `observation.images.randomized_wrist_left`.

With `both`, the single-task and multi-task training scripts select the standard views for the active control mode. A generic LeRobot reader can see all six views. Use the same RGB mode for all tasks you plan to merge.

For training on an already converted or merged dataset, you can skip `videos/observation.images.randomized_*/` when downloading files. Keep `meta/`, `data/`, the standard video directories, and either `provenance/` for a single task or `sources.json` for a merged dataset. State, actions, and tactile readings share the same Parquet files. To merge datasets locally, download all video streams declared in each input dataset, including the randomized views in `both` mode.

The converter preserves RGB from the ego camera and both wrist cameras, state and action vectors for both hands, floating-point tactile data, and statistics. Each `observation.tactile.<side>.<finger>` field stores a 240 × 240 deformation map in millimeters. Each `observation.finger_wrench.<side>` field stores a 5 × 6 array. Each row contains `Fx, Fy, Fz, Tx, Ty, Tz` for one finger, expressed in the local axes of the elastomer rigid body about its origin. Forces are in N and torques in N·m.

Each policy declares the tactile inputs it needs. ACT-TAC uses `deform_map` and tactile π0.5 uses `finger_wrench`. To add a tactile policy, declare `tactile_modalities` in its configuration class and implement the input processing. Training and evaluation select fields by control mode and modality. Checkpoints include the resolved configuration.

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

If you move the original replay data, pass `--source-root` to `prepare` with the path to the task's replay directory. Use `--tactile-modalities deform_map` for ACT-TAC or `--tactile-modalities finger_wrench` for a policy that uses wrenches. Pass both values if the policy uses both signals. The service and policy must declare the same modalities.

Once the service is running, append the following options to the training command. Set `env_eval_freq=0` to disable simulation evaluation.

```bash
--env-config="outputs/env/$task.client.json" --env_eval_freq=20000 \
--policy.device=cuda:0 --eval.batch_size=6 --eval.n_episodes=50
```

## 4. Resume training and run standalone evaluation

To resume, run the training entry point with `--config_path=<pretrained_model>/train_config.json --resume=true --steps=100000`. The `steps` value specifies the total number of training steps. For a single task, keep the same `--task` and `--control-mode`. ACT-TAC checkpoints that include a tactile encoder restore its trained weights.

To evaluate a saved checkpoint, run the following command.

```bash
python -m tools.training.single_task.evaluate \
  --task "$task" --control-mode single_right --env-config "outputs/env/$task.client.json" \
  --checkpoint "outputs/diffusion-$task/checkpoints/last/pretrained_model" \
  --policy.device=cuda:0 --eval.batch_size=6 --eval.n_episodes=50
```

The file `pretrained_model/integration.json` records the control mode, dataset conventions, and tactile features. Evaluation writes `eval_info.json` and a separate file for each round, such as `remote_eval/eval_0001.json`. Use `--save-episodes N` to set the number of episodes recorded per task. For short runs, use `--eval.max_episode_steps` to cap episode length. Reports for capped runs carry the `smoke_test` label.
