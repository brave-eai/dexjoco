# Download and read DexJoCo2 Raw

[DexJoCo2 Raw](https://huggingface.co/datasets/DexJoCo/DexJoCo2-Raw) provides the original
float32 deformation maps in millimeters, teleoperation inputs and native replay data.
For policy training and evaluation, [download DexJoCo2 LeRobot](../../training/README.md#download-lerobot-data)
directly. Both releases cover the same 1,800 demonstrations.

## Start with one task

Run from `dexjoco2/` with Python 3.11 and `zstd` (`sudo apt install zstd` on Ubuntu).
Download the 100 USB demonstrations and inspect the first step on CPU.
The example prints the episode ID, frame count and the shapes and types of the
action, wrist poses and fingertip force and torque readings.

```bash
python -m pip install -e .
python -m tools.data.public_dataset download --repo-id DexJoCo/DexJoCo2-Raw \
  --tasks insert_usb --packages core --output data/dexjoco2
python examples/read_dataset.py --root data/dexjoco2 --task insert_usb --step 0
```

## Select tasks and packages

Pass one or more [task IDs](../../../src/dexjoco2/tasks/README.md) to `--tasks`.
Omitting it selects every task. Choose the packages you need with `--packages`.

| Package | Data in each episode directory |
| --- | --- |
| `core` | Actions, robot and object states in `episode.zarr`, contact measurements in `contacts.zarr` |
| `tactile` | Deformation maps in `maps.zarr` in millimeters, one 240 × 240 map per fingertip per frame |
| `teleop` | Glove poses, validity masks and Vive poses in `inputs.zarr` |
| `rgb_standard` | Three MP4 videos under `videos/` and camera calibration in `capture.json` |
| `rgb_randomized` | The same views with randomized appearance, lighting and cameras |

To add tactile maps and standard videos, request only the missing packages.
Existing task directories are never overwritten.

```bash
python -m tools.data.public_dataset download --repo-id DexJoCo/DexJoCo2-Raw \
  --tasks insert_usb --packages tactile rgb_standard --output data/dexjoco2
```

For all 18 tasks and five packages, choose a fresh directory. Allow space for
about 47 GB of archives in the Hub cache **plus** the extracted data.

```bash
python -m tools.data.public_dataset download --repo-id DexJoCo/DexJoCo2-Raw \
  --packages core tactile teleop rgb_standard rgb_randomized --output data/full
```

To add packages from the same release later, pass the printed commit hash to
`--revision`. For local archives, replace
`--repo-id DexJoCo/DexJoCo2-Raw` with `--local /path/to/release`. This directory
must contain `metadata/` and the selected archives. Keep the output outside it.

## Read an aligned step

Run the [reading example](../../../examples/read_dataset.py) again after adding
packages to see the new arrays and video paths for the same step.

```bash
python examples/read_dataset.py --root data/dexjoco2 --task insert_usb --step 0
```

Use `--episode-id` with a demonstration ID from `<package>/<task>/<episode_id>/`
to select another recording. Match packages by this ID. The index in
`metadata/episodes.parquet` also lists episodes you haven't downloaded.
Each video frame `i` shows the observation before action `i`. For glove poses, check
[`glove_node_pose_valid`](../../../docs/data-format.md#teleoperation-and-diagnostics) first.

Raw videos include the wrist views that LeRobot masks. For policy evaluation,
follow the [camera and arm rules](../../training/README.md#prepare-data-for-training).
For `cabinet_retrieval`, use only the standard ego view.

## Assemble and replay

For **action replay**, use `core` directly. Add `--tactile` to recompute touch
during the simulation. For **state replay with recorded touch**, combine
`core` and `tactile` after downloading both packages.

```bash
python -m tools.data.public_dataset assemble --root data/dexjoco2 --tasks insert_usb
```

This writes a separate [native episode](../../../docs/data-format.md) for each
demo under `assembled/insert_usb/`. Allow extra disk space for copies of the
state, contact and tactile arrays. Both source packages stay unchanged.
For a fresh download, `--packages core tactile --assemble-tactile` performs
both steps in one command.

After [installing the simulator](../../../docs/installation.md), replace
`REPLACE_WITH_DEMO_UUID` with the episode ID printed by the reading example.
Choose the [replay mode](../../../docs/replay.md#choose-a-mode) for your data.

```bash
episode_id=REPLACE_WITH_DEMO_UUID
python scripts/replay_data.py --task insert_usb --replay-mode action \
  --input "data/dexjoco2/core/insert_usb/$episode_id"
python scripts/replay_data.py --task insert_usb --replay-mode state \
  --input "data/dexjoco2/assembled/insert_usb/$episode_id"
```
