# Training π0.5

Choose a configuration from the `configs/` directory under the single-task or multi-task entry point. The default base weights are `lerobot/pi05_base`. To use local files, set `--policy.pretrained_path` to the weights directory and `--policy.text_tokenizer_name` to the tokenizer directory. See the [training guide](../../README.md) for installation instructions.

| Configuration | Training method | Action layers on initial expansion from 32 to 62 dimensions | Checkpoint contents |
| --- | --- | --- | --- |
| `pi05.json` | DexJoCo1 LoRA | Reinitialize both input and output layers, including biases | Full model |
| [`pi05_deform.json`](../pi05_deform/README.md) | DexJoCo1 LoRA with current fingertip deformation maps | Same as `pi05.json` | Full model including the map encoder and projection |
| [`pi05_wrench.json`](../pi05_wrench/README.md) | DexJoCo1 LoRA with fingertip forces and torques from the current frame | Same as `pi05.json` | Full model and tactile processor |

All three configurations use the local `openpi_lora.py` implementation, which follows the DexJoCo1 patch for per-head computation and initialization. LoRA uses rank 16 for the PaliGemma language layers and rank 32 for the Gemma action expert. In each layer of both components, LoRA covers the attention projections (q, k, v, o) and MLP projections (gate, up, down). The original parameters of these components stay frozen.

Training updates all parameters of the vision encoder, the vision-to-language projection, and the time and action projections. This setup works with an unmodified LeRobot installation. It is incompatible with PEFT, freezing the vision encoder, or training only the action expert.

With `expand_action=true`, the first load from a narrower base model can reinitialize both action layers. If only the state width changes, the action layers retain their weights. Single-hand control uses 31 action dimensions within an internal capacity of 32. Bimanual control uses 62 action dimensions.

All three templates enable gradient checkpointing. The default token limit is 512 for `pi05.json` and `pi05_deform.json`, and 1,024 for `pi05_wrench.json`. The tokenizer raises an error if the combined task text and state exceed the limit.

For the first run, select the JSON configuration and base weights. To resume, use the saved `train_config.json` with `--resume=true`. To evaluate, point `--checkpoint` to `pretrained_model`. Both entry points load the model and processors according to the saved policy type and skip the initial expansion.
