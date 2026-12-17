# DexJoCo2 documentation

[Project overview](../README.md) · [Task guide](../src/dexjoco2/tasks/README.md) · [Asset credits](../ASSET_CREDITS.md)

## Workflows

| Goal | Steps |
| --- | --- |
| Explore a scene | [Install the simulator](installation.md) → [Check the assets](../examples/README.md#check-assets) → [Open the viewer](../README.md#open-a-scene) |
| Record demonstrations | [Set up the SDK](../third_party/README.md) → [Bind trackers](installation.md#build-the-client-and-bind-trackers) → [Collect](collection.md) |
| Reproduce a result | [Choose a replay mode](replay.md#choose-a-mode) → [Read the report](replay.md#read-the-report) → [Diagnose divergence](replay.md#diagnose-divergence) |
| Train and evaluate a policy | [Download LeRobot by task and modality](../tools/training/README.md#download-lerobot-data) → [Train on one task](../tools/training/README.md#3-train-on-a-single-task) or [merge tasks](../tools/training/multi_task/README.md) |
| Use Raw recordings | [Download by task and package](../tools/data/public_dataset/README.md) → [Read a step](../examples/read_dataset.py) → [Assemble recorded touch](../tools/data/public_dataset/README.md#assemble-and-replay) |
| Work offline | [Install data tools](installation.md#offline-data-tools) → [Read arrays](data-format.md) → [Inspect an episode](../examples/README.md#inspect-an-episode) |

## Command reference

Run commands from the DexJoCo2 directory after [installation](installation.md).
Replace `insert_usb` with a [task ID](../src/dexjoco2/tasks/README.md).
Use `--help` for all options. The launcher forwards collection flags to `collect_data.py`.

| Command | Purpose |
| --- | --- |
| `python examples/replay_demo.py --task insert_usb` | [Watch the bundled recording](../examples/README.md#watch-a-usb-insertion) without tracking hardware. |
| `python examples/run_env.py --task insert_usb` | [Reset, observe and control a task](../examples/README.md#control-a-task). |
| `python tools/assets/view_scene.py --task insert_usb` | Open a paused scene. |
| `python scripts/teleop/start_manus.py --build-only` | Compile the Manus client. |
| `python scripts/teleop/send_vive_pose.py --list-devices` | List paired trackers. |
| `python scripts/start_collection.py --task insert_usb` | Start input services and record. |
| `python scripts/collect_data.py --task insert_usb` | Record with [services already running](collection.md#manual-input-services). |
| `python scripts/replay_data.py --task insert_usb` | Replay the latest complete demonstration. |
| `python examples/inspect_episode.py --input "$episode"` | [Inspect a local episode](../examples/README.md#inspect-an-episode). Set `episode` to its directory first. |

## Technical reference

- [Runtime modules](architecture.md) and [task implementation](../src/dexjoco2/tasks/README.md#adding-or-changing-a-task)
- [Asset layout](../assets/README.md), [robot assembly](../assets/robots/README.md) and [task models](../assets/tasks/README.md)
- [Collection layouts](collection.md#layouts), [replay randomization](replay.md#randomization) and [episode timing](data-format.md#timing)
