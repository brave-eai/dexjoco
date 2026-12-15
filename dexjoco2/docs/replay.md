# Replay a demonstration

[Collect](collection.md) · [Episode format](data-format.md) · [Task guide](../src/dexjoco2/tasks/README.md)

Use the [simulation environment](installation.md#simulation-environment) with the
task assets available. The standard `scripts/replay_data.py` command runs headless by default and needs no teleoperation
hardware. The source episode is read-only. Each run writes a separate result.

To try replay without downloading a dataset, run `python examples/replay_demo.py`.
This [example](../examples/README.md#watch-a-usb-insertion) opens a window and
uses state playback by default. Add `--replay-mode action` to test the recorded
actions in physics or `--headless` to export without opening a window.

## Choose a mode

| | `action` (default) | `state` |
| --- | --- | --- |
| Purpose | Test whether recorded requests reproduce the task | Render the recorded trajectory from different cameras or with different materials |
| Motion | Restore reset and preparation, solve wrist IK and advance physics | Set named joints and object poses at each recorded frame |
| Task outcome | Evaluated again | Copied from the source, `outcome_origin=source` |
| RGB and optional depth | Render the new execution | Render the restored geometry |
| Tactile | Recompute when enabled | Copy source observations or omit them |
| Check | `replay_validation` | `state_playback_validation` |

A successful state playback does not establish that the actions will succeed in physics.
Pose restoration cannot reconstruct contact caches, friction history or the controller's internal state.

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
| `--camera-config recorded` | Default. Restore the recorded calibration. Choose `current` explicitly to use today's settings if the recording lacks complete calibration. |
| `--resolution`, `--aspect-ratio` | Select a preset. For explicit dimensions set both `--camera-width` and `--camera-height`. |
| `--camera-fit expand` or `crop` | Expand the field of view (default) or crop about the center when changing the aspect ratio. |
| `--renderer rtx` or `pathtracing` | Default RTX. Path tracing defaults to 128 samples per pixel, adjustable with `--samples-per-pixel`. |
| `--crf`, `--preset` | H.264 quality and speed, default 18 and `veryfast` |
| `--save-depth`, `--depth-preview` | Save optical-axis depth in meters and optionally render a preview video. |
| `--tactile`, `--no-tactile` | Default follows the source modality. State playback cannot synthesize missing tactile data. |
| `--tactile-method tacmap_li` or `tacmap` | Select the contact depth method for action replay. State playback preserves the source method. |
| `--tactile-preview` | Render a preview from the tactile arrays. |

## Randomization

Replay normally keeps the recorded layout and uses the base appearance.
`--random` enables visual variation once per episode. The per-category switches
only take effect with this master switch. Pass the same `--random-seed` and
source episode ID to reproduce choices with the same assets and configuration.
The recorder's layout seed controls a different operation.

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

**Appearance.** Core objects sample the base appearance and the entries in their
`appearances/catalog.json`. The Hanoi disks share a choice. The two screw boxes also
share a choice, independent of the bin. Workspace and background targets come from
each task's `ENVIRONMENT_APPEARANCES` policy, including whether the original is eligible.
Choices are applied in a USD session layer. See `replay_randomization.kinds` for
the configured categories, candidates, sampling groups and selected variants.

**Lighting.** Control intensity, temperature, position and direction separately with
`--no-random-lighting-intensity`, `--no-random-lighting-temperature`,
`--no-random-lighting-position` and `--no-random-lighting-direction`.
Room temperature spans 2700–6500 K. Intensity combines room, group and fixture
multipliers. The final range is 0.6–1.6 times baseline, or 0.75–1.35 for `fold_glasses`.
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
| `saved` | The writer finished. A completed replay can still fail the task. |
| `success` | The action execution met the task rule, or state playback inherited the source outcome. |
| `replay_validation.passed` | Action replay executed the source horizon, matched the ending and passed the state checks including the final observation. |
| `state_playback_validation` | Errors after setting recorded geometric states. It does not measure IK or dynamics. |
| `configuration_differences`, `replay_differences`, `asset_differences` | Differences in configuration, behavior, calibration, assets and physics settings. Inspect the details even when the task succeeds. |

The validator compares the initial state, pre-action observations and the final
low-dimensional observation. The default absolute tolerance for common states is
`1e-6`. Task-specific fields use `REPLAY_TOLERANCES`. Robot quality checks use the
active sides. Object and task comparisons still apply to the full task.
A passing result does not establish pixel equality or identical touch maps.

The [asset fingerprint](../assets/README.md#environment-appearances) includes
Markdown files under each task. When `asset_differences` lists only documentation,
the hashes reflect text edits. Check the individual file paths before diagnosing
a physics change.

Changes to mechanisms, parameters, calibration or tactile method produce warnings
and differences in the report. They do not by themselves prevent playback.
Corrupt data, invalid numerical values, missing structures needed to execute
actions, invalid timing and physics errors are reported as errors. Documented
missing-device sentinels are valid in their designated fields.

## Diagnose divergence

1. **Check the source.** Use [the inspector](../examples/README.md#inspect-an-episode).
   Verify the task, operating mode, timing, recorded camera settings and end reason.
2. **Check the first observation.** Action replay restores the recorded task geometry,
   `reset_recipe`, wrist calibration and physical-step initialization. Recorded root
   transforms already include the desk offset. Adding it again or resampling from
   seed alone changes the initial state.
3. **Find the first differing action.** The controller solves IK again from `data/action`.
   Stored IK inputs are diagnostic. Even after a new success it runs the remaining
   source actions without appending another success tail. Compare measured joints,
   tracking status and object motion in order.
4. **Check the solver and assets.** Collection and replay set the PhysX CPU worker
   count to zero to run CPU work synchronously. Parallel contact-pair processing
   caused order-dependent differences in the drill task. Check `cpu_physics_threads`
   and `cpu_physics_dispatcher` in `simulation_configuration` alongside solver,
   material, collision and mass properties. Equal scene hashes alone cannot establish
   equivalent physics. [Asset fingerprints](../src/dexjoco2/simulation/assets.py)
   cover the task tree and declared shared dependencies, including documentation
   and unused variants, but do not recursively hash the robot directory.
5. **Separate sensor changes from motion.** Check geometry, fingertip poses and contact
   sample freshness before comparing tactile depth. To test appearance without another
   physics run, render the same episode in state mode.

[Execution](../src/dexjoco2/replay/runner.py) · [Validation](../src/dexjoco2/replay/validation.py) · [State playback](../src/dexjoco2/replay/state.py) · [Export](../src/dexjoco2/replay/export.py)
