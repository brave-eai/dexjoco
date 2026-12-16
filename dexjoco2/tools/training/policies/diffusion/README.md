# Diffusion Policy

Install LeRobot with the `diffusion` extra. The template uses two observation frames to predict 64 action steps and executes 30 steps at a time. It sets `drop_n_last_frames` to 33 for these prediction and execution windows. LeRobot resets the observation history and action queue at the start of each evaluation episode.
