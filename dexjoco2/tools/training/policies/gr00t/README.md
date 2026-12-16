# GR00T N1.7

The single-task and multi-task directories each provide a `configs/gr00t.json` template for fine-tuning. Install LeRobot 0.7.1 with the `groot` extra. The policy uses `nvidia/GR00T-N1.7-3B` as its base model, and the processor requires `nvidia/Cosmos-Reason2-2B`. Both templates use `new_embodiment`, absolute actions, and a maximum internal width of 132 for state and action vectors. If you change the training duration, set `--steps` and `--policy.max_steps` to the same value.

The project directory and configuration filename use `gr00t` with two zeros. LeRobot 0.7.1 uses `groot` with two lowercase letters o for both the registered policy and the dependency extra. Keep `"type": "groot"` in the configuration.
