# Examples and checks

Run commands from `dexjoco2/`. Use the [simulation environment](../docs/installation.md#simulation-environment)
for replay and robot control. On CPU, [inspect the bundled episode](#inspect-an-episode)
or [read a downloaded demonstration](#read-a-downloaded-demonstration).

For policy evaluation, [check your Leaderboard policy](leaderboard/README.md)
with synthetic single-arm and two-arm observations before opening a simulator.

## Watch a USB insertion

The [replay example](../src/dexjoco2/cli/demo.py) uses one [bundled recording](data/insert_usb.zip)
from [DexJoCo2 Raw](https://huggingface.co/datasets/DexJoCo/DexJoCo2-Raw).
It contains 220 actions at 30 Hz (7.33 seconds) and fingertip measurements.
The simulator renders the camera views during replay.

```bash
dexjoco2-demo --task insert_usb
dexjoco2-demo --task insert_usb --replay-mode action --headless
```

The first command opens a window and displays the recorded poses. The second
executes the actions in physics and evaluates success again. Look for `REPLAY_COMPLETE saved=1/1`
and open `videos/ego.mp4` in the new episode under `outputs/insert_usb/replays/`.
For the physics run, check `replay_validation.passed` in the [report](../docs/replay.md#read-the-report).
The report can show differences in asset hashes and simulator settings since collection.

The example prints the extracted input directory under `outputs/insert_usb/examples/`
and reuses it on subsequent runs. Pass `--task NAME --input PATH` to use your
own episode. Only `insert_usb` has a bundled recording.

## Control a task

```bash
dexjoco2-run --task insert_usb
dexjoco2-run --task childproof_bottle --headless --steps 60
```

[The control example](../src/dexjoco2/cli/run.py) resets the environment and lifts the active wrists.
USB insertion uses the right arm. The bottle task uses both arms. The example
prints the right arm height and ends with `ENV_COMPLETE`. Expect `success=False`
because the lift alone does not complete either task.

To try a policy, replace the motion inside the loop in `run()`. Use `observation`
to compute a 58-value target in right, then left order. Each side contains a
world wrist position in meters, a unit quaternion in `wxyz` order and 22 hand
joint angles in radians. The observed `state.tcp_pose` describes Panda link 7.
`initial_targets()` converts it to the wrist frame using the loaded robot.
The inactive arm holds its starting pose. See the [task guide](../src/dexjoco2/tasks/README.md)
for other tasks.

## Read a downloaded demonstration

Follow the [dataset guide](../tools/data/public_dataset/README.md#start-with-one-task)
to download one or more packages. [read_dataset.py](read_dataset.py) reads an
aligned step from the available packages without starting the simulator.

```bash
python examples/read_dataset.py --root data/dexjoco2 --task insert_usb --step 0
```

## Inspect an episode

With the [offline tools](../docs/installation.md#offline-data-tools), unpack the
sample into a new directory. You can also set `episode` to the input path printed
by the replay example and skip extraction. The [reader](inspect_episode.py)
accepts the directory or its `episode.zarr` store.

```bash
episode=$(mktemp -d)
python -m zipfile -e examples/data/insert_usb.zip "$episode"
python examples/inspect_episode.py --input "$episode"
python examples/inspect_episode.py --input "$episode/episode.zarr" --row 0 --check-videos
```

The JSON output describes the active sides, timing, first success, array shapes and
types, preparation steps, the selected action and the final low-dimensional state.
Use `--check-videos` to include per-camera frame counts and durations.
Recordings that defer RGB capture until replay may have no videos.
See the [episode format](../docs/data-format.md) for field definitions.

## Check assets

```bash
dexjoco2-check-assets --task insert_usb
dexjoco2-check-assets
```

Repeat `--task` for a subset or omit it for all tasks. The [checker](../tools/assets/check_assets.py)
validates references, units, scene roots, robot assemblies and selected task geometry.
It does not run physics. Use [action replay](../docs/replay.md) to evaluate behavior.

Look for `ASSETS_PASS` for every selected task and `SHARED_ROBOTS_PASS` with
the expected count. The upstream Sharpa hand layers can emit USD warnings for
empty fingertip `visuals` references. The [hand wrappers](../assets/robots/README.md#tactile-maps)
disable those visuals. Investigate other unresolved references separately.

## Practice with hardware

After [setting up the gloves and trackers](../docs/installation.md#teleoperation-hardware),
practice the bottle task with both hands. Click **Enable** to start tracking and
**Hold** to pause. The simulator pauses when the task ends.

```bash
dexjoco2-collect --task childproof_bottle --no-record
```
