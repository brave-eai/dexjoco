# π0.5 with a ResNet18 tactile encoder

This [π0.5](../pi05/README.md) variant uses a 240 × 240 deformation map from each active fingertip. It accepts [grayscale videos or depth maps in millimeters](../../README.md#lite-and-raw).

## Training

Run these examples from `dexjoco2/` with the [π0.5 extra](../../README.md#choose-a-policy) installed in `lerobot`. Add `--dry-run` to check the dataset before training.

By default, the tactile encoder starts with random weights and trains jointly with π0.5. Batch normalization stays frozen. To initialize the encoder from [UniVTAC](https://github.com/univtac/UniVTAC) weights, add `--tactile-pretrained-checkpoint /path/to/encoder.pth` to the training command.

### Single task

[Download `power_screwdriving`](../../README.md#download-lerobot-data) with `--modalities rgb tactile`.

```bash
python -m tools.training.single_task.train \
  --config_path=tools/training/single_task/configs/pi05_deform.json \
  --task power_screwdriving --control-mode single_right \
  --dataset.root=datasets/lerobot/power_screwdriving \
  --output_dir=outputs/single-pi05-deform \
  --batch_size=1 --policy.device=cuda:0
```

### Multiple tasks

[Download and merge the bottle and screwdriving tasks](../../multi_task/README.md#download-and-merge-tasks) with `--modalities rgb tactile`.

```bash
python -m tools.training.multi_task.train \
  --config_path=tools/training/multi_task/configs/pi05_deform.json \
  --dataset.root=datasets/lerobot/joint --task-sampling balanced \
  --output_dir=outputs/joint-pi05-deform \
  --batch_size=1 --policy.device=cuda:0
```

Checkpoints with a separate embedding for each fingertip require the original encoder for evaluation or training.

To [resume training](../../README.md#4-resume-training-and-run-standalone-evaluation), use the saved `train_config.json` with `--resume=true`.

## Evaluation

Set `--checkpoint` to the `pretrained_model/` directory from your training run.

For [single-task evaluation](../../README.md#connect-to-isaac-sim-for-online-evaluation), pass `--tactile-modalities deform_map` when preparing the simulation environment. [Multi-task evaluation](../../multi_task/README.md#evaluation) reads the tactile settings from the checkpoint.

## Tactile input

All fingers share one [ResNet18 encoder](tactile_backbone.py). Separate embeddings identify the hand and finger. Following the [LeFlexiTac π0.5 implementation](https://github.com/TNA001-AI/lerobot_tactile/blob/6e59779ac4a711155474477e7ab6997d7160ead0/src/lerobot/policies/pi05/modeling_pi05.py), π0.5 inserts the fingertip tokens between image and text tokens in PaliGemma.
