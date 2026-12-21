# Diffusion Policy

Install the [`diffusion` extra](../../README.md#choose-a-policy). Use `diffusion.json` for RGB and robot state or [`diffusion_deform.json`](../diffusion_deform/SOURCE.md) to include fingertip deformation maps.

Both presets use two observation frames to predict 64 action steps and execute 30 steps before replanning.
