# DexJoCo2 documentation

[Project overview](../README.md) · [Task guide](../src/dexjoco2/tasks/README.md) · [Asset credits](../ASSET_CREDITS.md)

## Workflows

| Goal | Steps |
| --- | --- |
| Explore a scene | [Install the simulator](installation.md) → [Check the assets](../examples/README.md#check-assets) → [Open the viewer](../README.md#open-a-scene) |
| Evaluate on the Leaderboard | [Try a short evaluation](leaderboard.md#2-try-a-short-evaluation) → [Check your policy](leaderboard.md#3-check-your-policy) → [Run the full evaluation](leaderboard.md#4-run-the-full-evaluation) → [Export your result](leaderboard.md#5-review-and-export-your-result) |
| Record demonstrations | [Set up the gloves and trackers](installation.md#teleoperation-hardware) → [Collect](collection.md) |
| Reproduce a result | [Choose a replay mode](replay.md#choose-a-mode) → [Read the report](replay.md#read-the-report) → [Diagnose divergence](replay.md#diagnose-divergence) |
| Train and evaluate a policy | [Set up LeRobot](../tools/training/README.md#1-set-up-the-environments-and-policies) → [Download data](../tools/training/README.md#download-lerobot-data) → [Single-task guide](../tools/training/README.md#3-train-on-a-single-task) or [multi-task guide](../tools/training/multi_task/README.md) |
| Use Raw recordings | [Download by task and package](../tools/data/public_dataset/README.md) → [Read a step](../examples/read_dataset.py) → [Assemble recorded touch](../tools/data/public_dataset/README.md#assemble-and-replay) |
| Work offline | [Install data tools](installation.md#offline-data-tools) → [Read arrays](data-format.md) → [Inspect an episode](../examples/README.md#inspect-an-episode) |

## Command reference

The examples use paths relative to `dexjoco2/`. Use `--help` to see command options and
the [task guide](../src/dexjoco2/tasks/README.md) for task IDs.

### Simulation and collection

Activate the [`dexjoco2` environment](installation.md#simulation-environment).

| Command | Purpose |
| --- | --- |
| `dexjoco2-demo --task insert_usb` | [Watch the bundled USB recording](../examples/README.md#watch-a-usb-insertion). |
| `dexjoco2-run --task insert_usb` | [Reset, observe and control a task](../examples/README.md#control-a-task). |
| `dexjoco2-leaderboard` | [Check a policy, evaluate it and validate submissions](leaderboard.md). |
| `dexjoco2-check-assets --task insert_usb` | [Check the scene and robot assets](../examples/README.md#check-assets). |
| `dexjoco2-view --task insert_usb` | Open a paused scene. |
| `dexjoco2-manus --build-only` | Compile the Manus client. |
| `dexjoco2-vive --list-devices` | List paired trackers. |
| `dexjoco2-collect --task insert_usb` | Start input services and record. |
| `dexjoco2-collect-manual --task insert_usb` | Record with [services already running](collection.md#manual-input-services). |
| `dexjoco2-replay --task insert_usb` | Replay the latest complete demonstration. |
| `python examples/inspect_episode.py --input "$episode"` | [Inspect a local episode](../examples/README.md#inspect-an-episode). Set `episode` to its directory first. |

### Training and evaluation

Activate the [`lerobot` environment](../tools/training/README.md#1-set-up-the-environments-and-policies).

| Command | Purpose |
| --- | --- |
| `dexjoco2-download` | [Download LeRobot data](../tools/training/README.md#download-lerobot-data) by task and modality. |
| `dexjoco2-convert`, `dexjoco2-convert-batch` | [Convert Raw recordings](../tools/training/README.md#optional-conversion-from-raw) for one or more tasks. |
| `dexjoco2-merge` | [Combine tasks](../tools/training/multi_task/README.md#download-and-merge-tasks) into one dataset. |
| `dexjoco2-train`, `dexjoco2-eval` | [Train or evaluate a single-task policy](../tools/training/README.md#3-train-on-a-single-task). |
| `dexjoco2-prepare-env`, `dexjoco2-serve` | [Configure and start the simulation server](../tools/training/README.md#connect-to-isaac-sim-for-online-evaluation). |
| `dexjoco2-train-multi`, `dexjoco2-eval-multi` | [Train or evaluate a multi-task policy](../tools/training/multi_task/README.md). |

## Technical reference

- [Leaderboard ranking rules](leaderboard.md#ranking-rules)
- [Runtime modules](architecture.md) and [task implementation](../src/dexjoco2/tasks/README.md#adding-or-changing-a-task)
- [Asset layout](../assets/README.md), [robot assembly](../assets/robots/README.md) and [task models](../assets/tasks/README.md)
- [Collection layouts](collection.md#layouts), [replay randomization](replay.md#randomization) and [episode timing](data-format.md#timing)
