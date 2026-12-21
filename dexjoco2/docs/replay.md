# Replay a demonstration

[Collect](collection.md) · [Episode format](data-format.md) · [Task guide](../src/dexjoco2/tasks/README.md)

Run commands from `dexjoco2/` with the [simulation environment and assets](installation.md#simulation-environment).

- **Bundled USB example.** Run [`python examples/replay_demo.py`](../examples/README.md#watch-a-usb-insertion)
  to watch the recorded motion in a window. Add `--replay-mode action` to test the
  actions in physics or `--headless` to export videos without opening a window.
- **Your recordings.** Use `scripts/replay_data.py` for the [commands below](#commands-and-outputs).
  It defaults to action replay without a window. Each run saves a separate result.

## Choose a mode

| | `action` (default) | `state` |
| --- | --- | --- |
| Purpose | Test whether recorded requests reproduce the task | Render the recorded trajectory from different cameras or with different materials |
| Motion | Start from the recorded setup and execute wrist and finger targets in physics | Restore joint and object poses at each recorded frame |
| Task outcome | Evaluated again | Copied from the source, `outcome_origin=source` |
| RGB and optional depth | Render the new execution | Render the restored geometry |
| Tactile | Recompute when enabled | Copy source observations or omit them |
| Check | `replay_validation` | `state_playback_validation` |

## Commands and outputs

```bash
# Latest complete demo in outputs/insert_usb/demos
python scripts/replay_data.py --task insert_usb

# Replace example with the recorded episode directory
episode=outputs/insert_usb/demos/example
python scripts/replay_data.py --task insert_usb --input "$episode" --resolution 1080p
python scripts/replay_data.py --task insert_usb --input "$episode" --replay-mode state

# All complete episodes directly under the input directory
python scripts/replay_data.py --task insert_usb --input outputs/insert_usb/demos
```

`--input` also accepts an `episode.zarr` store. Match `--task` to the source.
Results and `replay_report_*.json` go under `outputs/<task>/replays/` unless you
supply `--out-dir`. Use `--gui` for an interactive window and `--debug` for detailed
diagnostics. Run `python scripts/replay_data.py --help` for all options.

### Camera and rendering options

| Options | Effect |
| --- | --- |
| `--camera-config recorded` | Restore the recorded calibration (default). Use `--camera-config current` if the recording lacks complete calibration. |
| `--resolution`, `--aspect-ratio` | Select a preset. For explicit dimensions set both `--camera-width` and `--camera-height`. |
| `--camera-fit expand` or `crop` | Expand the field of view (default) or crop about the center when changing the aspect ratio. |
| `--renderer rtx` or `pathtracing` | Default RTX. Path tracing defaults to 128 samples per pixel, adjustable with `--samples-per-pixel`. |
| `--crf`, `--preset` | H.264 quality and speed, default 18 and `veryfast` |
| `--save-depth`, `--depth-preview` | Save optical-axis depth in meters and optionally render a preview video. |
| `--tactile`, `--no-tactile` | Default follows the source modality. State playback cannot synthesize missing tactile data. |
| `--tactile-method tacmap_li` or `tacmap` | Select the contact depth method for action replay. State playback preserves the source method. |
| `--tactile-preview` | Render a preview from the tactile arrays. |

## Randomization

Replay keeps the recorded layout. Add `--random` to vary appearance, lighting and
cameras once per episode. Use the switches below with `--random` to keep selected
features fixed. To repeat the same choices, use the same source episode,
`--random-seed`, assets and configuration.

```bash
# Vary object, work surface and background appearances, lighting and cameras
python scripts/replay_data.py --task hanoi --random --random-seed 42

# Keep the recorded geometry, core appearance, lighting and cameras
python scripts/replay_data.py --task hanoi --replay-mode state --random --random-seed 42 \
  --no-random-core-appearance --no-random-lighting --no-random-camera

# Change only camera rotation
python scripts/replay_data.py --task hanoi --replay-mode state --random --random-seed 42 \
  --no-random-core-appearance --no-random-workspace-appearance \
  --no-random-background-appearance --no-random-lighting --no-random-camera-position
```

**Appearance.** Objects, work surfaces and backgrounds can vary independently.
The Hanoi disks share one appearance. The two screw boxes also share a choice,
independent of the bin. See `replay_randomization.kinds` in `metadata.json`
for the selected variants.

**Lighting.** Control intensity, temperature, position and direction separately with
`--no-random-lighting-intensity`, `--no-random-lighting-temperature`,
`--no-random-lighting-position` and `--no-random-lighting-direction`.
Light color temperature spans 2700–6500 K. Intensity ranges from 0.6 to 1.6
times baseline, or 0.75 to 1.35 for `fold_glasses`.
Ceiling fixtures move up to 10 cm horizontally and 5 cm vertically. Work lights
move up to 15 cm and cabinet strips up to 2 cm. Directional adjustments are
limited to 10°. See [lighting](../src/dexjoco2/randomization/lighting.py).

**Cameras.** Disable translation or rotation with `--no-random-camera-position`
or `--no-random-camera-rotation`. The ego camera moves up to 3 cm along each
robot-horizontal frame axis, with local pitch and yaw up to 5° each and roll up
to 2°. Wrist cameras move up to 1 cm per link7 axis and rotate by up to 5° about
a sampled local axis. See [camera sampling](../src/dexjoco2/randomization/camera.py).

## Read the report

Open the batch JSON and each episode's `metadata.json`. Check these fields separately.

| Field | Interpretation |
| --- | --- |
| `saved` | Replay files were saved. Check `success` for the task outcome. |
| `success` | The action execution met the task rule, or state playback inherited the source outcome. |
| `replay_validation.passed` | Action replay ran all recorded steps, matched the ending and passed the state checks through the final observation. |
| `state_playback_validation` | Differences between recorded and restored poses. |
| `configuration_differences`, `replay_differences`, `asset_differences` | Differences in configuration, behavior, calibration, assets and physics settings. Inspect the details even when the task succeeds. |

Validation compares robot, object and task states. The default absolute tolerance
is `1e-6`, with task-specific limits in `REPLAY_TOLERANCES`. Compare camera
images and tactile maps separately.

The [asset fingerprint](../assets/README.md#environment-appearances) includes
Markdown files under each task. When `asset_differences` lists only documentation,
the hashes reflect text edits. Check the individual file paths before diagnosing
a physics change.

## Diagnose divergence

1. **Check the source.** Use [the inspector](../examples/README.md#inspect-an-episode).
   Verify the task, operating mode, timing, recorded camera settings and end reason.
2. **Check the first observation.** Action replay restores the recorded task geometry,
   `reset_recipe`, wrist calibration and physical-step initialization. Recorded root
   transforms already include the desk offset. Adding it again or resampling from
   seed alone changes the initial state.
3. **Find the first differing action.** Action replay uses inverse kinematics
   to compute arm joint targets from the wrist poses in `data/action`. Compare
   measured joints, tracking status and object motion at the first mismatch.
4. **Compare physics settings.** Even with the same assets, changes in solver,
   material, collision or mass settings can affect the result. Check
   `cpu_physics_threads` and `cpu_physics_dispatcher` in `simulation_configuration`
   as well, especially for `power_screwdriving`.
5. **Separate sensor changes from motion.** Check geometry, fingertip poses and contact
   sample freshness before comparing tactile depth. To test appearance without another
   physics run, render the same episode in state mode.

[Execution](../src/dexjoco2/replay/runner.py) · [Validation](../src/dexjoco2/replay/validation.py) · [State playback](../src/dexjoco2/replay/state.py) · [Export](../src/dexjoco2/replay/export.py)
