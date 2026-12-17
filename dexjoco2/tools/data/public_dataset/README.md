# Download and read DexJoCo2 Raw

[DexJoCo2 Raw](https://huggingface.co/datasets/DexJoCo/DexJoCo2-Raw) provides the original
float32 deformation maps in millimetres, teleoperation inputs and native replay data.
For policy training and evaluation, [download DexJoCo2 LeRobot](../../training/README.md#download-lerobot-data)
directly. Both releases cover the same 1,800 demonstrations.

Run these commands from `dexjoco2/` with Python 3.11. Downloading and reading Raw
works on CPU without Isaac Sim, tracking hardware or simulation assets.

## Start with one task

Install the `zstd` executable for compressed archives (`sudo apt install zstd`
on Ubuntu). The following commands download the 100 USB demonstrations and
read the first action, wrist poses and fingertip forces and torques.

```bash
python -m pip install -c constraints.txt -e '.[dataset]'
python -m tools.data.public_dataset download --repo-id DexJoCo/DexJoCo2-Raw \
  --tasks insert_usb --packages core --output data/dexjoco2
python examples/read_dataset.py --root data/dexjoco2 --task insert_usb --step 0
```

## Select tasks and packages

Pass one or more [task IDs](../../../src/dexjoco2/tasks/README.md) to `--tasks`.
Omitting it selects every task. Use any combination of the following packages.

| Package | Data in each episode directory |
| --- | --- |
| `core` | Actions, robot and object states in `episode.zarr`, contact measurements in `contacts.zarr` |
| `tactile` | Fingertip maps in `maps.zarr`, shaped `(T, 2, 5, 240, 240)` in millimeters |
| `teleop` | Glove poses, validity masks and Vive poses in `inputs.zarr` |
| `rgb_standard` | Three MP4 videos under `videos/` and camera calibration in `capture.json` |
| `rgb_randomized` | The same views with randomized appearance, lighting and cameras |

To add tactile maps and standard videos to the first download, request only the
missing packages. Existing task directories are never overwritten. The downloader
checks the release manifest before adding data, verifies SHA-256 checksums and
compares episode IDs across packages extracted together.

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

The downloader prints the exact Hub commit it uses. Pass that hash to
`--revision` to use the same release later. For local archives, replace
`--repo-id DexJoCo/DexJoCo2-Raw` with `--local /path/to/release`. This directory
must contain `metadata/` and the selected archives. Keep the output outside it.

## Read an aligned step

The [reading example](../../../examples/read_dataset.py) selects a demonstration
from `metadata/episodes.parquet`. The index covers the full release, even for a
partial download. Each installed package uses `<package>/<task>/<episode_id>/`.
Use the demonstration UUID in the directory name to join modalities. Each RGB
capture has its own replay UUID and refers back to the demo via `source_episode_id`.

```bash
python examples/read_dataset.py --root data/dexjoco2 --task insert_usb --step 0
```

Add `--episode-id UUID` to select another demonstration. The example reads the
installed arrays and prints their shapes, dtypes and corresponding video paths.
Frame `i` shows the observation before action `i`. Check `glove_node_pose_valid`
before using hand inputs. For `cabinet_retrieval` evaluation use only the standard
Ego image and mask both wrist views. For `single_right` tasks, mask the left
wrist view and use right-hand supervision and control. LeRobot exports replace
restricted standard and randomized wrist streams with black frames.

## Assemble and replay

The simulator can replay actions directly from a Core episode. Add `--tactile`
to recompute touch during physics replay. To use **recorded** tactile maps in
state replay, combine Core and Tactile after the incremental download above.

```bash
python -m tools.data.public_dataset assemble --root data/dexjoco2 --tasks insert_usb
```

This writes a separate [native episode](../../../docs/data-format.md) for each
demo under `assembled/insert_usb/`. Allow extra disk space for copies of the
state, contact and tactile arrays. Both source packages stay unchanged.
For a fresh download, `--packages core tactile --assemble-tactile` performs
both steps in one command. Assembly is optional for direct array access.

After [installing the simulator](../../../docs/installation.md), choose one UUID
printed by the reading example and use it in both [replay modes](../../../docs/replay.md).

```bash
episode_id=REPLACE_WITH_DEMO_UUID
python scripts/replay_data.py --task insert_usb --replay-mode action \
  --input "data/dexjoco2/core/insert_usb/$episode_id"
python scripts/replay_data.py --task insert_usb --replay-mode state \
  --input "data/dexjoco2/assembled/insert_usb/$episode_id"
```
