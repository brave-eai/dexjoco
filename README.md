<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/pics/DexJoCo2-White-Bright.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/pics/DexJoCo2-Black.svg">
    <img src="docs/pics/DexJoCo2-Black.svg" alt="DexJoCo2" width="538">
  </picture>
</p>

<p align="center">
  <a href="https://dexjoco.github.io/"><img src="https://img.shields.io/badge/GitHub-Page-FF6B00?style=flat-square&logo=github&logoColor=white" alt="Project Homepage"></a>
  <a href="https://dexjoco.github.io/#datasets"><img src="https://img.shields.io/badge/🤗%20HF-Dataset-FFD21E?style=flat-square" alt="DexJoCo2 datasets on Hugging Face"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="MIT License"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> ·
  <a href="#environment-api">Environment API</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="#datasets">Datasets</a> ·
  <a href="#training">Training</a> ·
  <a href="#citation">Citation</a>
</p>

**DexJoCo2** is a benchmark, dataset, and toolkit for visuotactile dexterous manipulation.

- **Visuotactile Simulation**
- **18 Dexterous Manipulation Tasks**
- **Policy Training & Evaluation**
- **1,800 Human Demonstrations**

## Visuotactile Demonstrations

<table>
  <tr>
    <td align="center" width="25%">
      <a href="https://dexjoco.github.io/assets/video/dexjoco2/pipette_transfer_ego_tactile_960x1080.mp4"><img src="docs/pics/dexjoco2/pipette_transfer.webp" width="100%" alt="Pipette transfer with fingertip contact maps"></a>
      <br><a href="dexjoco2/src/dexjoco2/tasks/README.md#pipette_transfer">Pipette Transfer</a>
    </td>
    <td align="center" width="25%">
      <a href="https://dexjoco.github.io/assets/video/dexjoco2/power_screwdriving_ego_tactile_960x1080.mp4"><img src="docs/pics/dexjoco2/power_screwdriving.webp" width="100%" alt="Power drill with fingertip contact maps"></a>
      <br><a href="dexjoco2/src/dexjoco2/tasks/README.md#power_screwdriving">Screwdriving</a>
    </td>
    <td align="center" width="25%">
      <a href="https://dexjoco.github.io/assets/video/dexjoco2/card_swiping_ego_tactile_960x1080.mp4"><img src="docs/pics/dexjoco2/card_swiping.webp" width="100%" alt="Card swipe with fingertip contact maps"></a>
      <br><a href="dexjoco2/src/dexjoco2/tasks/README.md#card_swiping">Card Swiping</a>
    </td>
    <td align="center" width="25%">
      <a href="https://dexjoco.github.io/assets/video/dexjoco2/insert_usb_ego_tactile_960x1080.mp4"><img src="docs/pics/dexjoco2/insert_usb.webp" width="100%" alt="USB insertion with fingertip contact maps"></a>
      <br><a href="dexjoco2/src/dexjoco2/tasks/README.md#insert_usb">USB Insertion</a>
    </td>
  </tr>
</table>

Click an image to watch a demonstration or a task name to see the success criteria.

[Browse All Tasks →](dexjoco2/src/dexjoco2/tasks/README.md)

## News

- **[2026.12]** DexJoCo datasets have surpassed **100,000 downloads** on [Hugging Face](https://huggingface.co/DexJoCo/datasets)!
- **[2026.12]** **DexJoCo2** is now available, featuring 1,800 human demonstrations across 18 visuotactile manipulation tasks. [Code](dexjoco2/) · [Raw](https://huggingface.co/datasets/DexJoCo/DexJoCo2-Raw) · [LeRobot](https://huggingface.co/datasets/DexJoCo/DexJoCo2-LeRobot)
- **[2026.11]** [RLinf](https://github.com/RLinf/RLinf) now supports SFT and PPO training for CNN and π₀.₅ policies on DexJoCo. [Tutorial](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/dexjoco.html)
- **[2026.11]** **DexJoCo v1.1** introduces native LeRobot integration for policy training and evaluation. [Code](https://github.com/brave-eai/dexjoco/tree/v1.1) · [Dataset](https://huggingface.co/datasets/DexJoCo/DexJoCo-Datasets-v1.1)

[View All News →](https://dexjoco.github.io/#news)

## Quick Start

DexJoCo2 requires Linux and a compatible NVIDIA RTX GPU. Install DexJoCo2 using Conda.

```bash
cd dexjoco2
conda env create -f environment.yml
conda activate dexjoco2
```

To test your installation, replay the bundled USB insertion from `dexjoco2/`.

```bash
python examples/replay_demo.py
```

The example restores recorded poses and saves three videos under `outputs/insert_usb/replays/`. Add `--headless` to run without a window.

[Installation Guide →](dexjoco2/docs/installation.md#simulation-environment)

## Environment API

To send wrist and finger targets to the robot, run the control example from `dexjoco2/`.

```bash
python examples/run_env.py
```

To test your own policy, replace the wrist motion in the control loop with targets computed from the current observation.

[Control Example →](dexjoco2/examples/run_env.py) · [API Guide →](dexjoco2/examples/README.md#control-a-task)

## Evaluation

To evaluate a LeRobot checkpoint, start the simulation server, then run the evaluation in a second terminal. Results are saved in `eval_info.json`.

[Simulation Server Setup →](dexjoco2/tools/training/README.md#connect-to-isaac-sim-for-online-evaluation) · [Evaluation Guide →](dexjoco2/tools/training/README.md#4-resume-training-and-run-standalone-evaluation)

## Datasets

DexJoCo2 provides **1,800 human demonstrations across 18 tasks** (11 single-arm and 7 bimanual), with 100 demonstrations per task. Standard and visually randomized replays share synchronized robot states, actions, and tactile data.

| Dataset | Best for | Full download |
| --- | --- | ---: |
| [DexJoCo2 LeRobot](https://huggingface.co/datasets/DexJoCo/DexJoCo2-LeRobot) | Training and evaluating policies with per-task LeRobot v3 datasets and fingertip deformation videos | 19.32 GB |
| [DexJoCo2 Raw](https://huggingface.co/datasets/DexJoCo/DexJoCo2-Raw) | Inspecting original recordings, measuring deformation in millimeters, or using teleoperation inputs | 46.85 GB |

To save disk space, download only the tasks and modalities you need.

[Download Guide →](dexjoco2/tools/training/README.md#download-lerobot-data) · [Data Format →](dexjoco2/docs/data-format.md)

## Training

Use LeRobot to train a policy on a single task or across multiple tasks.

[Single-Task Training →](dexjoco2/tools/training/README.md) · [Multi-Task Training →](dexjoco2/tools/training/multi_task/README.md)

<a id="guides"></a>

## Advanced Usage

| Guide | Description |
| --- | --- |
| [Data Collection](dexjoco2/docs/collection.md) | Record demonstrations with Vive trackers and Manus gloves. |
| [Trajectory Replay](dexjoco2/docs/replay.md#choose-a-mode) | Replay recorded actions or robot states. |
| [Domain Randomization](dexjoco2/docs/replay.md#randomization) | Randomize lighting, materials, and camera poses. |
| [Offline Data Access](dexjoco2/tools/data/public_dataset/README.md) | Read raw recordings on a CPU without installing Isaac Sim. |

[View All Documentation →](dexjoco2/docs/README.md)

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

## License and Support

Original code is available under the [MIT License](LICENSE). See [DexJoCo2](dexjoco2/README.md#license) and [DexJoCo 1](dexjoco1/README.md#license-and-support) for third-party terms.

Demonstration images from the [project website](https://dexjoco.github.io/#tasks-title) use [DexJoCo2 Raw recordings](https://huggingface.co/datasets/DexJoCo/DexJoCo2-Raw#license-and-attribution) by the DexJoCo2 contributors (2026), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

[Report an issue](https://github.com/brave-eai/dexjoco/issues)
