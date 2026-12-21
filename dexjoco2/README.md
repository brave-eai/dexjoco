# DexJoCo2

DexJoCo2 is a benchmark and toolkit for visuotactile dexterous manipulation in
Isaac Sim and Isaac Lab. Its 18 tasks use Franka Panda arms and Sharpa Wave hands.
You can record demonstrations with Vive trackers and Manus gloves, replay actions
in physics, or render new camera views from recorded states.

[Website](https://dexjoco.github.io/) · [LeRobot dataset](https://huggingface.co/datasets/DexJoCo/DexJoCo2-LeRobot) · [Raw dataset](https://huggingface.co/datasets/DexJoCo/DexJoCo2-Raw) · [Project overview](../README.md)

[Installation](docs/installation.md) · [Task guide](src/dexjoco2/tasks/README.md) · [Commands](docs/README.md#command-reference) · [Asset credits](ASSET_CREDITS.md) · [All guides](docs/README.md)

## Quick start

From the repository root, run `cd dexjoco2` once before following this guide.

**Enter the Leaderboard.** [Run a short trial](docs/leaderboard.md#2-try-a-short-evaluation)
with the bundled example, then [evaluate your policy](docs/leaderboard.md#3-check-your-policy)
on the Sync or Real-Time Async board.

**Train and evaluate a policy.** [Set up LeRobot](tools/training/README.md#1-set-up-the-environments-and-policies)
and [download the tasks and videos you need](tools/training/README.md#download-lerobot-data).
Include fingertip videos for policies that use deformation maps. All downloads
include fingertip forces and torques.

**Read Raw recordings on CPU.** Follow the [Raw guide](tools/data/public_dataset/README.md#start-with-one-task)
to download one task and inspect the first action, wrist poses and fingertip forces.

### Run the simulator

Watch a recorded USB insertion and send your own actions to a simulated robot.
On a CPU, you can [inspect the bundled recording offline](examples/README.md#inspect-an-episode).

On [Linux x86-64 with a compatible RTX GPU](docs/installation.md#simulation-environment),
install Conda and Git LFS.

```bash
conda env create -f environment.yml
conda activate dexjoco2
python -m pip check
git lfs install --local
git lfs pull --include="$(git rev-parse --show-prefix)assets/**" --exclude=""
dexjoco2-check-assets --task insert_usb
```

**Watch the demonstration.** This [example](src/dexjoco2/cli/demo.py) restores the
recorded poses and saves three camera videos under `outputs/insert_usb/replays/`.

```bash
dexjoco2-demo --task insert_usb
```

**Control the robot.** The [environment example](src/dexjoco2/cli/run.py) resets the
task, reads observations and sends wrist and finger targets at 30 Hz. The right
wrist rises and returns twice. The example exits after 180 control steps.

```bash
dexjoco2-run --task insert_usb
```

Add `--headless` to either command to run without a window. See the
[examples guide](examples/README.md) to modify the motion or run a physics replay.

## Open a scene

```bash
dexjoco2-view --task insert_usb
```

The viewer opens a paused scene. For a headless test, append
`--headless --play --steps 120` to the viewer command.
See [installation](docs/installation.md) for pip setup and troubleshooting.

## Record a demonstration

Complete the [hardware setup](docs/installation.md#teleoperation-hardware) first.
The USB task uses the right hand.

```bash
dexjoco2-collect --task insert_usb
```

When the inputs are ready, click **Start collection**. Press **R** to discard
an attempt. After success, keep controlling the hand until the recorder saves
the episode under `outputs/insert_usb/demos/` and resets.

See [collection](docs/collection.md) for practice mode, camera options and layouts.
Keep device identifiers in the untracked `teleop.local.toml` file.

## Replay an episode

The commands below use your latest recording in `outputs/insert_usb/demos/`.
For other inputs, see the [bundled example](examples/README.md#watch-a-usb-insertion)
or [replay a DexJoCo2 Raw episode](tools/data/public_dataset/README.md#assemble-and-replay).
**Action replay** tests whether the recorded actions reproduce the outcome.
**State replay** renders the recorded poses and keeps the original result.

```bash
# Action replay
dexjoco2-replay --task insert_usb

# State replay
dexjoco2-replay --task insert_usb --replay-mode state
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
