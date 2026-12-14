<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/pics/dexjoco_logo_dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/pics/dexjoco_logo_light.svg">
    <img src="docs/pics/dexjoco_logo_light.svg" alt="DexJoCo" height="110">
  </picture>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2605.16257"><img src="https://img.shields.io/badge/arXiv-2605.16257-b31b1b?style=flat-square" alt="arXiv"></a>
  <a href="https://dexjoco.github.io/"><img src="https://img.shields.io/badge/GitHub-Page-FF6B00?style=flat-square&logo=github&logoColor=white" alt="Project Homepage"></a>
  <a href="https://huggingface.co/datasets/DexJoCo/DexJoCo-Datasets-v1.1"><img src="https://img.shields.io/badge/🤗%20HF-Dataset-FFD21E?style=flat-square" alt="HF Dataset"></a>
  <a href="https://huggingface.co/papers/2605.16257"><img src="https://img.shields.io/badge/🤗%20HF-Paper-FFD21E?style=flat-square" alt="HF Paper"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="License"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="dexjoco1/README.md">Full guide</a> ·
  <a href="#datasets">Datasets</a> ·
  <a href="#versions">Versions</a> ·
  <a href="#citation">Citation</a>
</p>

# DexJoCo

DexJoCo is a MuJoCo benchmark and toolkit for task-oriented dexterous manipulation. We collected **1,100 human demonstrations across 11 tasks**, with 100 demonstrations per task. DexJoCo 1 v1.1 supports replay and policy evaluation with LeRobot.

> [!IMPORTANT]
> **DexJoCo 1 now lives in [`dexjoco1/`](dexjoco1/).** If you updated an existing checkout, run `cd dexjoco1` from the repository root and repeat the [installation steps](dexjoco1/README.md#installation) there. Use this directory for all examples. Python imports and CLI names are unchanged.

## Tasks

The five bimanual tasks require both hands to coordinate. For example, one hand aims the camera while the other presses the shutter.

<table width="100%">
  <tr>
    <td align="center" width="20%">
      <img src="dexjoco1/docs/pics/photograph_4.png" alt="Take a photo" width="100%">
      <br><sub>Take a photo</sub>
    </td>
    <td align="center" width="20%">
      <img src="dexjoco1/docs/pics/ipad_2.png" alt="Unlock an iPad" width="100%">
      <br><sub>Unlock an iPad</sub>
    </td>
    <td align="center" width="20%">
      <img src="dexjoco1/docs/pics/assembly_3.png" alt="Insert a peg" width="100%">
      <br><sub>Insert a peg</sub>
    </td>
    <td align="center" width="20%">
      <img src="dexjoco1/docs/pics/hanoi_3.png" alt="Finish the Tower of Hanoi" width="100%">
      <br><sub>Finish the Tower of Hanoi</sub>
    </td>
    <td align="center" width="20%">
      <img src="dexjoco1/docs/pics/microwave_2.png" alt="Use a microwave" width="100%">
      <br><sub>Use a microwave</sub>
    </td>
  </tr>
</table>

The six single-arm tasks cover tool use and everyday object manipulation.

<table width="100%">
  <tr>
    <td align="center" width="16.66%">
      <img src="dexjoco1/docs/pics/water_plant_4.png" alt="Water a plant" width="100%">
      <br><sub>Water a plant</sub>
    </td>
    <td align="center" width="16.66%">
      <img src="dexjoco1/docs/pics/hammer_3.png" alt="Drive a nail" width="100%">
      <br><sub>Drive a nail</sub>
    </td>
    <td align="center" width="16.66%">
      <img src="dexjoco1/docs/pics/glass_1.png" alt="Fold glasses" width="100%">
      <br><sub>Fold glasses</sub>
    </td>
    <td align="center" width="16.66%">
      <img src="dexjoco1/docs/pics/tongs_3.png" alt="Squeeze tongs" width="100%">
      <br><sub>Squeeze tongs</sub>
    </td>
    <td align="center" width="16.66%">
      <img src="dexjoco1/docs/pics/bucket_4.png" alt="Lift a bucket" width="100%">
      <br><sub>Lift a bucket</sub>
    </td>
    <td align="center" width="16.66%">
      <img src="dexjoco1/docs/pics/mouse_3.png" alt="Click a mouse" width="100%">
      <br><sub>Click a mouse</sub>
    </td>
  </tr>
</table>

<a id="installation"></a>

## Quick start

Use Python 3.12 or newer with [uv](https://docs.astral.sh/uv/getting-started/installation/) and [FFmpeg](dexjoco1/docs/install_ffmpeg.md). For Conda, follow the [alternative installation instructions](dexjoco1/README.md#installation).

```bash
git clone https://github.com/brave-eai/dexjoco.git
cd dexjoco/dexjoco1
uv sync --locked
```

<details>
<summary>Verify the installation with one simulation step</summary>

Run this from `dexjoco1/`. It loads the watering task without rendering images or downloading a dataset.

```bash
uv run python - <<'PY'
from contextlib import closing
from dexjoco.configs import DexJoCoEnvConfig

config = DexJoCoEnvConfig(task="water_plant", render_mode="none")
envs = config.create_envs(n_envs=1)["dexjoco"]
with closing(next(iter(envs.values()))) as env:
    observations, _ = env.reset(seed=0)
    env.step(observations["agent_pos"])
    print("Water plant simulation ready")
PY
```

The command prints `Water plant simulation ready` after the first step.

</details>

## Datasets

Download [DexJoCo-Datasets-v1.1](https://huggingface.co/datasets/DexJoCo/DexJoCo-Datasets-v1.1) for training and replay. The dataset provides two renderings of the same demonstrations in LeRobot format. Both preserve the recorded object placement. `rand_obj` uses fixed cameras, while `rand_full` randomizes camera poses, lighting and table textures. Each group contains 1,100 episodes, for a total of **2,200 episodes**.

<a id="replay-success-rate"></a>

In the [v1.1 validation run](dexjoco1/README.md#replay-success-rate), **all 2,200 episodes replayed successfully**. The run restored each recorded initial state, used quaternion actions and held the final action for up to 60 extra steps. See the [reference runtime](dexjoco1/docs/reproducibility.md) for the full configuration.

## Documentation

The [DexJoCo 1 guide](dexjoco1/README.md) contains the full installation and usage instructions.

| Goal | Guide |
| --- | --- |
| <a id="dataset-format"></a>Prepare training data | [Dataset layout](dexjoco1/README.md#datasets) · [Observation and action fields](dexjoco1/README.md#dataset-format) |
| <a id="replay-validation"></a>Replay demonstrations | [Validate actions](dexjoco1/README.md#replay-validation) · <a id="record-a-replay"></a>[Record camera views](dexjoco1/README.md#record-a-replay) |
| <a id="evaluate-a-policy"></a>Evaluate a policy | [LeRobot plugin and local EnvHub](dexjoco1/README.md#evaluate-a-policy) |
| <a id="todo"></a>Contribute | [Development and testing](dexjoco1/docs/development.md) · [Open tasks](dexjoco1/README.md#todo) |

## Versions

For new projects, start with **v1.1 on `main`**. To reproduce an earlier setup, use the matching version branch and follow its README.

| Version | Framework | Branch | Run commands from |
| --- | --- | --- | --- |
| v1.1 | LeRobot | [`main`](dexjoco1/README.md) | `dexjoco1/` |
| v1.1 (original layout) | LeRobot | [`dexjoco1-v1.1`](https://github.com/brave-eai/dexjoco/tree/dexjoco1-v1.1) | Repository root |
| v1.0 | OpenPI | [`dexjoco1-v1.0`](https://github.com/brave-eai/dexjoco/tree/dexjoco1-v1.0) | Repository root |

## Citation

```bibtex
@misc{wang2026dexjocobenchmarktoolkittaskoriented,
      title={DexJoCo: A Benchmark and Toolkit for Task-Oriented Dexterous Manipulation on MuJoCo},
      author={Hanwen Wang and Weizhi Zhao and Xiangyu Wang and Siyuan Huang and He Lin and Boyuan Zheng and Rongtao Xu and Gang Wang and Yao Mu and He Wang and Lue Fan and Hongsheng Li and Zhaoxiang Zhang and Tieniu Tan},
      year={2026},
      eprint={2605.16257},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2605.16257},
}
```

## License and support

DexJoCo code is available under the [MIT License](LICENSE). See [third-party asset licenses](dexjoco1/README.md#license-and-support) for the bundled robot models.

<a id="acknowledgments"></a>

See the [community acknowledgments](dexjoco1/README.md#acknowledgments) or [open an issue](https://github.com/brave-eai/dexjoco/issues).
