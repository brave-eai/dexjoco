# GR00T N1.7

Install the [`groot` extra](../../README.md#choose-a-policy) and select [`gr00t.json` for one task](../../single_task/configs/gr00t.json) or [`gr00t.json` for multiple tasks](../../multi_task/configs/gr00t.json). Both presets fine-tune `nvidia/GR00T-N1.7-3B` and require `nvidia/Cosmos-Reason2-2B` for input processing.

If you change the training duration, set `--steps` and `--policy.max_steps` to the same value.
