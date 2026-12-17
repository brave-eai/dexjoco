# π0.5 with fingertip deformation maps

Use `pi05_deform.json` for RGB, robot state, task text and current fingertip deformation. It inherits the [π0.5 DexJoCo1 LoRA recipe](../pi05/README.md). For a comparison with the same camera and action settings, use `pi05.json` for vision and state alone or `pi05_wrench.json` for the six-axis fingertip wrench variant.

## Inputs and fusion

The [LeFlexiTac π0.5 implementation](https://github.com/TNA001-AI/lerobot_tactile/blob/6e59779ac4a711155474477e7ab6997d7160ead0/src/lerobot/policies/pi05/modeling_pi05.py) inspired the shared tactile CNN and continuous prefix tokens. The local implementation uses stock `lerobot[pi]==0.7.1`. It needs neither the reference checkout nor separate tactile weights.

- Use the [dataset converter](../../README.md) with the `tactile` package. Each `observation.tactile.<side>.<finger>` is a 240 × 240 map. Legacy datasets store depths in millimeters (0–15). Lite datasets store TacMap gray levels (0–255) in lossless H.264 videos. Wrist camera selection follows the existing task rules. The policy ignores wrenches.
- `single_right` uses five maps. `bimanual` uses ten, right hand first. Within each hand the order is thumb, index, middle, ring, pinky. State and action dimensions stay at 31 or 62. Missing maps cause an error.
- Training detects the encoding from the dataset. The encoder divides legacy depths by `deform_depth_scale_mm` (default 15) and Lite gray levels by 255. Resume and evaluation require the saved encoding. Max pooling reduces the map to 60 × 60 before three convolution blocks. A shared CNN produces 256 features per finger. A learned finger embedding distinguishes pads. A linear layer projects each token to the PaliGemma width.
- The prefix order is RGB tokens, tactile tokens, then the task and state prompt. Training and sampling both use LeRobot 0.7.1's continuous prefix slot. Keep visual and proprioceptive history disabled. The new encoder, finger embeddings and projection start from random weights and train jointly with the policy. Resume and evaluation restore the saved branch.

`--policy.tokens_per_finger=1` yields five or ten tokens. `--policy.deform_dropout=0.3` controls encoder dropout. Each prediction uses the current maps once per action chunk. The inherited default executes 50 actions before the next prediction. Set `--policy.n_action_steps=1` during training to save a policy that replans at every evaluation step. This increases inference cost.

## Train and resume

Run from the `dexjoco2/` directory. Select `--rgb-source standard`, `randomized` or `both` for a new run. For single-right episodes in a shared 62D policy, the reader masks the left wrist and left finger maps. The loss excludes inactive left actions. To work offline, add `--policy.pretrained_path="$BASE" --policy.text_tokenizer_name="$TOKENIZER"` to the initial training command. Use `--dry-run` to check the dataset before loading weights.

```bash
task=power_screwdriving
dataset="datasets/lerobot/$task"
run="outputs/pi05-deform-$task"
python -m tools.training.single_task.train \
  --config_path=tools/training/single_task/configs/pi05_deform.json \
  --task "$task" --control-mode single_right --dataset.root="$dataset" \
  --policy.device=cuda:0 --batch_size=1 --output_dir="$run"
```

```bash
ckpt="$run/checkpoints/last/pretrained_model"
python -m tools.training.single_task.train \
  --config_path="$ckpt/train_config.json" --resume=true --steps=100000 \
  --task "$task" --control-mode single_right
```

`steps` is the total target. Keep the same dataset, task and control mode. For bimanual single-task runs use `bimanual` throughout.

## Single-task evaluation

Set `ISAAC_PYTHON` to the simulator launcher. Use a separate terminal for the service. For Docker, follow the [shared mount instructions](../../README.md) and add `--container` to `prepare`.

```bash
python -m tools.training.common.sim.prepare \
  --dataset-root "$dataset" --task "$task" --control-mode single_right \
  --tactile-modalities deform_map --dexjoco-root "$PWD" \
  --sim-python "$ISAAC_PYTHON" --sim-devices cuda:1 --max-envs 1 \
  --ipc-dir /tmp/dexjoco-deform --output "outputs/env/$task-deform.yaml"
python -m tools.training.common.sim.serve --config_path="outputs/env/$task-deform.yaml"
```

For evaluation during training, append `--env-config="outputs/env/$task-deform.client.json" --env_eval_freq=20000 --eval.batch_size=1` to the single-task train command. To evaluate separately, use the saved checkpoint.

```bash
python -m tools.training.single_task.evaluate \
  --task "$task" --control-mode single_right \
  --env-config "outputs/env/$task-deform.client.json" --checkpoint "$ckpt" \
  --policy.device=cuda:0 --eval.batch_size=1 --eval.n_episodes=50
```

## Multi-task training and evaluation

Use a [merged dataset](../../multi_task/README.md) with both hands. The suite starts its own workers and takes `deform_map` from the policy. For evaluation during training, add `--env_eval_freq=20000` and the simulator, IPC and evaluation options from the second command to the first.

```bash
python -m tools.training.multi_task.train \
  --config_path=tools/training/multi_task/configs/pi05_deform.json \
  --dataset.root=datasets/lerobot/joint --output_dir=outputs/joint-pi05-deform \
  --batch_size=1 --policy.device=cuda:0

python -m tools.training.multi_task.evaluate \
  --checkpoint outputs/joint-pi05-deform/checkpoints/last/pretrained_model \
  --sim-python "$ISAAC_PYTHON" --sim-devices cuda:1 \
  --ipc-dir /tmp/dexjoco-multi-deform --policy.device=cuda:0 \
  --eval.batch_size=1 --eval.n_episodes=50
```

For a brief connectivity check use `--eval.n_episodes=1 --eval.max_episode_steps=2`. Capped reports are marked `smoke_test`. Run `python -m pytest -q tests/test_pi05_deform.py` for offline tests without base weights or Isaac Sim.
