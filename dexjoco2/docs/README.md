# DexJoCo2 documentation

[Project overview](../README.md) · [Task guide](../src/dexjoco2/tasks/README.md) · [Asset credits](../ASSET_CREDITS.md)

## Workflows

| Goal | Steps |
| --- | --- |
| Explore a scene | [Install the simulator](installation.md) → [Check the assets](../examples/README.md#check-assets) → [Open the viewer](../README.md#open-a-scene) |
| Record demonstrations | [Set up the gloves and trackers](installation.md#teleoperation-hardware) → [Collect](collection.md) |
| Reproduce a result | [Choose a replay mode](replay.md#choose-a-mode) → [Read the report](replay.md#read-the-report) → [Diagnose divergence](replay.md#diagnose-divergence) |
| Train and evaluate a policy | [Set up LeRobot](../tools/training/README.md#1-set-up-the-environments-and-policies) → [Download data](../tools/training/README.md#download-lerobot-data) → [Single-task guide](../tools/training/README.md#3-train-on-a-single-task) or [multi-task guide](../tools/training/multi_task/README.md) |
| Use Raw recordings | [Download by task and package](../tools/data/public_dataset/README.md) → [Read a step](../examples/read_dataset.py) → [Assemble recorded touch](../tools/data/public_dataset/README.md#assemble-and-replay) |
| Work offline | [Install data tools](installation.md#offline-data-tools) → [Read arrays](data-format.md) → [Inspect an episode](../examples/README.md#inspect-an-episode) |

## Command reference

Run commands from `dexjoco2/` after [installation](installation.md).
Use `--help` to see the options for each command. See the [task guide](../src/dexjoco2/tasks/README.md) for task IDs.

| Command | Purpose |
| --- | --- |
| `python examples/replay_demo.py --task insert_usb` | [Watch the bundled USB recording](../examples/README.md#watch-a-usb-insertion). |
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
