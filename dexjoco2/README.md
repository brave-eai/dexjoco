# DexJoCo2

DexJoCo2 is a benchmark and toolkit for visuotactile dexterous manipulation in
Isaac Sim and Isaac Lab. Its 18 tasks use Franka Panda arms and Sharpa Wave hands.
You can record demonstrations with Vive trackers and Manus gloves, replay actions
in physics, or render new camera views from recorded states.

[Website](https://dexjoco.github.io/) · [LeRobot dataset](https://huggingface.co/datasets/DexJoCo/DexJoCo2-LeRobot) · [Raw dataset](https://huggingface.co/datasets/DexJoCo/DexJoCo2-Raw) · [Project overview](../README.md)

[Installation](docs/installation.md) · [Task guide](src/dexjoco2/tasks/README.md) · [Commands](docs/README.md#command-reference) · [Asset credits](ASSET_CREDITS.md) · [All guides](docs/README.md)

## Quick start

From the repository root, run `cd dexjoco2` once before following this guide.

**Train and evaluate a policy.** [Download DexJoCo2 LeRobot](tools/training/README.md#download-lerobot-data)
by task and modality. All 1,800 demonstrations are available in LeRobot v3 format.
Choose standard RGB, randomized RGB or both, and add fingertip videos for tactile policies.
The [training guide](tools/training/README.md) covers offline training and Isaac Sim evaluation.

**Read Raw recordings on CPU.** Follow the [Raw guide](tools/data/public_dataset/README.md#start-with-one-task)
to download one task and read the first action, wrist poses and fingertip forces.
This works without Isaac Sim or simulation assets.

### Run the simulator

Watch a recorded USB insertion and send your own actions to a simulated robot.
Both examples run without trackers, gloves, the vendor SDK or a dataset download.
Without an RTX GPU, you can [inspect the bundled recording offline](examples/README.md#inspect-an-episode).

On [Linux x86-64 with a compatible RTX GPU](docs/installation.md#simulation-environment),
install Conda and Git LFS.

```bash
conda env create -f environment.yml
conda activate dexjoco2
python -m pip check
git lfs install --local
git lfs pull --include="$(git rev-parse --show-prefix)assets/**" --exclude=""
python tools/assets/check_assets.py --task insert_usb
```

**Watch the demonstration.** This [example](examples/replay_demo.py) restores the
recorded poses and saves three camera videos under `outputs/insert_usb/replays/`.

```bash
python examples/replay_demo.py --task insert_usb
```

**Control the robot.** The [environment example](examples/run_env.py) resets the
task, reads observations and sends wrist and finger targets at 30 Hz. The right
wrist rises and returns twice. The example exits after 180 control steps.

```bash
python examples/run_env.py --task insert_usb
```

Add `--headless` to either command to run without a window. See the
[examples guide](examples/README.md) to modify the motion or run a physics replay.

## Open a scene

```bash
python tools/assets/view_scene.py --task insert_usb
```

The viewer opens a paused scene. For a headless test, append
`--headless --play --steps 120` to the viewer command.
See [installation](docs/installation.md) for pip setup and troubleshooting.

## Record a demonstration

Complete the [hardware setup](docs/installation.md#teleoperation-hardware) first.
The USB task uses the right hand.

```bash
python scripts/start_collection.py --task insert_usb
```

When the inputs are ready, click **Start collection**. Press **R** to discard
an attempt. After success, keep controlling the hand until the recorder saves
the episode under `outputs/insert_usb/demos/` and resets.

See [collection](docs/collection.md) for practice mode, camera options and layouts.
Keep device identifiers in the untracked `teleop.local.toml` file.

## Replay an episode

The [DexJoCo2 Raw dataset](https://huggingface.co/datasets/DexJoCo/DexJoCo2-Raw) contains
1,800 human demonstrations. [Download and read selected tasks and modalities](tools/data/public_dataset/README.md)
or use the bundled [quick start](#quick-start) sample.

Run either command on the latest complete USB demonstration. **Action replay**
tests whether the recorded actions reproduce the outcome. **State replay**
renders the recorded poses and keeps the original result.

```bash
# Action replay
python scripts/replay_data.py --task insert_usb

# State replay
python scripts/replay_data.py --task insert_usb --replay-mode state
```

To select an episode, add `--input` followed by its directory. Each run writes a
separate result under `outputs/insert_usb/replays/`. See [replay validation](docs/replay.md#read-the-report)
and the [episode format](docs/data-format.md) to interpret the output.

## License

DexJoCo2's original code and documentation use the [MIT License](LICENSE).
The [Sharpa TacMap integration](src/dexjoco2/sensors/tacmap_sensor/SOURCE.md)
includes [Apache-2.0](src/dexjoco2/sensors/tacmap_sensor/LICENSE) and
[BSD-3-Clause](src/dexjoco2/sensors/tacmap_sensor/NOTICE) components.
See [asset credits](ASSET_CREDITS.md) and [SDK terms](third_party/README.md)
for third-party materials. The code license does not cover the datasets.
