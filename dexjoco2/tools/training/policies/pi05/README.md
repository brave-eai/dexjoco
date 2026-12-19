# π0.5

π0.5 takes RGB images, robot state, and a task instruction as input. The tactile variants add fingertip measurements from the current frame.

| Configuration | Tactile input | Prompt limit |
| --- | --- | --- |
| `pi05.json` | None | 512 tokens |
| [`pi05_deform.json`](../pi05_deform/README.md) | Deformation maps encoded by ResNet18 | 512 tokens |
| [`pi05_wrench.json`](../pi05_wrench/README.md) | Forces and torques in the state prompt | 1,024 tokens |

The prompt includes the task instruction and robot state.

## Fine-tuning

Following DexJoCo1, we apply low-rank adaptation (LoRA) to the attention and MLP layers of the PaliGemma language model (rank 16) and the Gemma action expert (rank 32). Their base weights remain frozen. We fully fine-tune the vision encoder, the vision-language projector, and the time and action projections.

The action space has 31 dimensions for one arm and 62 for two. When training a 62-dimensional policy from the 32-dimensional base model, we reinitialize the action input and output projections.

For right-hand tasks in a 62-dimensional action space, training sets the normalized left-arm targets to zero and excludes them from the loss. All three π0.5 variants use the same mask during inference. At each denoising step, the left-arm input is the initial noise for that action chunk multiplied by the current timestep.

## Training and evaluation

Choose a configuration from [single_task/configs](../../single_task/configs/) or [multi_task/configs](../../multi_task/configs/). All three use `lerobot/pi05_base` with gradient checkpointing enabled.

To use local files, set `--policy.pretrained_path` to the model directory and `--policy.text_tokenizer_name` to the tokenizer directory.

To resume training, pass the saved `train_config.json` to `--config_path` and set `--resume=true`. For evaluation, point `--checkpoint` to the saved `pretrained_model/` directory.

See the [single-task guide](../../README.md#3-train-on-a-single-task) and [multi-task guide](../../multi_task/README.md) for commands.
