# π0.5 with a ResNet18 tactile encoder

This [π0.5](../pi05/README.md) variant uses one [ResNet18 encoder](tactile_backbone.py) for all fingertips.

## Tactile input

The encoder accepts 240 × 240 deformation maps in millimeters or 8-bit grayscale. It handles normalization for both formats.

The policy projects each 512-dimensional ResNet18 feature to 256 dimensions and adds two learned embeddings, one for the hand and one for the finger. Both hands share the same five finger embeddings.

The policy then projects each fingertip feature to a 2,048-dimensional token. Following the [LeFlexiTac π0.5 implementation](https://github.com/TNA001-AI/lerobot_tactile/blob/6e59779ac4a711155474477e7ab6997d7160ead0/src/lerobot/policies/pi05/modeling_pi05.py), π0.5 inserts these tokens between the image and text tokens in PaliGemma.

## Training

Run the commands from `dexjoco2/` with a dataset that includes deformation maps. Add `--dry-run` to check the dataset before training.

By default, the tactile encoder starts with random weights and trains jointly with π0.5. Batch normalization stays frozen. To initialize the encoder from [UniVTAC](https://github.com/univtac/UniVTAC) weights, add `--tactile-pretrained-checkpoint /path/to/encoder.pth` to the training command.

### Single task

```bash
python -m tools.training.single_task.train \
  --config_path=tools/training/single_task/configs/pi05_deform.json \
  --task power_screwdriving --control-mode single_right \
  --dataset.root=datasets/lerobot/power_screwdriving \
  --output_dir=outputs/single-pi05-deform \
  --batch_size=1 --policy.device=cuda:0
```

### Multiple tasks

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
