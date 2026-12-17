<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/pics/DexJoCo2-White-Bright.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/pics/DexJoCo2-Black.svg">
    <img src="docs/pics/DexJoCo2-Black.svg" alt="DexJoCo2" width="538">
  </picture>
</p>

<p align="center">
  <a href="https://dexjoco.github.io/"><img src="https://img.shields.io/badge/GitHub-Page-FF6B00?style=flat-square&logo=github&logoColor=white" alt="Project Homepage"></a>
  <a href="https://huggingface.co/datasets/DexJoCo/DexJoCo2-LeRobot"><img src="https://img.shields.io/badge/🤗%20Dataset-LeRobot-FFD21E?style=flat-square" alt="DexJoCo2 LeRobot"></a>
  <a href="https://huggingface.co/datasets/DexJoCo/DexJoCo2-Raw"><img src="https://img.shields.io/badge/🤗%20Dataset-Raw-64748B?style=flat-square" alt="DexJoCo2 Raw"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="MIT License"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#datasets">Datasets</a> ·
  <a href="dexjoco2/README.md">Full guide</a> ·
  <a href="dexjoco2/src/dexjoco2/tasks/README.md">Tasks</a> ·
  <a href="dexjoco2/docs/README.md">Documentation</a> ·
  <a href="#citation">Citation</a>
</p>

**DexJoCo2** is a benchmark and toolkit for visuotactile dexterous manipulation in Isaac Sim and Isaac Lab. You can control Franka Panda arms with Sharpa Wave hands, record demonstrations and replay them with synchronized camera views and fingertip contact maps.

## Datasets

DexJoCo2 contains **1,800 human demonstrations across 18 tasks** in Isaac Sim. Each of the 11 single-arm and 7 bimanual tasks has 100 demonstrations. Standard and visually randomized replays of the same motion share synchronized robot states, actions, fingertip deformation maps and six-axis force and torque readings.

| Dataset | Best for | Full download |
| --- | --- | ---: |
| [DexJoCo2 LeRobot](https://huggingface.co/datasets/DexJoCo/DexJoCo2-LeRobot) | [Train and evaluate policies](dexjoco2/tools/training/README.md) with per-task LeRobot v3 datasets and ten TacMap videos | 19.32 GB |
| [DexJoCo2 Raw](https://huggingface.co/datasets/DexJoCo/DexJoCo2-Raw) | [Inspect original recordings](dexjoco2/tools/data/public_dataset/README.md), measure deformation in millimetres or use teleoperation inputs | 46.85 GB |

**Start with LeRobot** for policy learning. [Download by task and modality](dexjoco2/tools/training/README.md#download-lerobot-data). Across all 18 tasks, standard RGB and shared data take about 8.49 GB, or 11.53 GB with tactile videos.

<a id="tasks"></a>

## Visuotactile demonstrations

<table>
  <tr>
    <td align="center" width="25%">
      <a href="https://dexjoco.github.io/assets/video/dexjoco2/pipette_transfer_ego_tactile_960x1080.mp4"><img src="docs/pics/dexjoco2/pipette_transfer.webp" width="100%" alt="Pipette transfer with fingertip contact maps"></a>
      <br><a href="dexjoco2/src/dexjoco2/tasks/README.md#pipette_transfer">Pipette transfer</a>
    </td>
    <td align="center" width="25%">
      <a href="https://dexjoco.github.io/assets/video/dexjoco2/power_screwdriving_ego_tactile_960x1080.mp4"><img src="docs/pics/dexjoco2/power_screwdriving.webp" width="100%" alt="Power drill with fingertip contact maps"></a>
      <br><a href="dexjoco2/src/dexjoco2/tasks/README.md#power_screwdriving">Drive a screw</a>
    </td>
    <td align="center" width="25%">
      <a href="https://dexjoco.github.io/assets/video/dexjoco2/card_swiping_ego_tactile_960x1080.mp4"><img src="docs/pics/dexjoco2/card_swiping.webp" width="100%" alt="Card swipe with fingertip contact maps"></a>
      <br><a href="dexjoco2/src/dexjoco2/tasks/README.md#card_swiping">Swipe a card</a>
    </td>
    <td align="center" width="25%">
      <a href="https://dexjoco.github.io/assets/video/dexjoco2/insert_usb_ego_tactile_960x1080.mp4"><img src="docs/pics/dexjoco2/insert_usb.webp" width="100%" alt="USB insertion with fingertip contact maps"></a>
      <br><a href="dexjoco2/src/dexjoco2/tasks/README.md#insert_usb">Insert a USB drive</a>
    </td>
  </tr>
</table>

Click an image to watch a demonstration or a task name to see its success criteria. [Browse all tasks](dexjoco2/src/dexjoco2/tasks/README.md).

<a id="installation"></a>

## Quick start

On Linux with a compatible NVIDIA RTX GPU, follow the [installation guide](dexjoco2/docs/installation.md#simulation-environment) to set up the simulator and fetch the assets with Git LFS.

From the repository root, run `cd dexjoco2`. With the environment active, replay the bundled USB insertion without downloading a dataset or connecting tracking hardware.

```bash
python examples/replay_demo.py
```

The example restores recorded poses and saves three videos under `outputs/insert_usb/replays/`. Add `--headless` to run without a window.

To send wrist and finger targets to the robot, run the [control example](dexjoco2/examples/run_env.py) from the same directory.

```bash
python examples/run_env.py
```

## Guides

- [Record demonstrations](dexjoco2/docs/collection.md) with Vive trackers and Manus gloves.
- [Replay actions or states](dexjoco2/docs/replay.md#choose-a-mode) to check task success or render the recorded motion.
- [Randomize a scene](dexjoco2/docs/replay.md#randomization) by changing lighting, materials and camera poses.
- [Read Raw recordings on CPU](dexjoco2/tools/data/public_dataset/README.md) without installing Isaac Sim.

<a id="versions"></a>
<a id="replay-success-rate"></a>
<a id="dataset-format"></a>
<a id="replay-validation"></a>
<a id="record-a-replay"></a>
<a id="evaluate-a-policy"></a>
<a id="todo"></a>
<a id="acknowledgments"></a>

## DexJoCo 1

The original MuJoCo benchmark uses LeRobot for policy evaluation. Follow the [DexJoCo 1 guide](dexjoco1/README.md) and run commands from `dexjoco1/` in a separate environment.

For the original repository layout, see [v1.1 (LeRobot)](https://github.com/brave-eai/dexjoco/tree/dexjoco1-v1.1) or [v1.0 (OpenPI)](https://github.com/brave-eai/dexjoco/tree/dexjoco1-v1.0).

## Citation

[DexJoCo2 citation](https://dexjoco.github.io/#citation) · [DexJoCo 1 paper](https://arxiv.org/abs/2605.16257) · [DexJoCo 1 BibTeX](dexjoco1/README.md#citation)

## License and support

Original code is available under the [MIT License](LICENSE). See [DexJoCo2](dexjoco2/README.md#license) and [DexJoCo 1](dexjoco1/README.md#license-and-support) for third-party terms.

Demonstration images from the [project website](https://dexjoco.github.io/#tasks-title) use [DexJoCo2 Raw recordings](https://huggingface.co/datasets/DexJoCo/DexJoCo2-Raw#license-and-attribution) by the DexJoCo2 contributors (2026), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

[Report an issue](https://github.com/brave-eai/dexjoco/issues)
