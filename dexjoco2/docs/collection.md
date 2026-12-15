# Collect demonstrations

[Installation](installation.md#teleoperation-hardware) · [Tasks](../src/dexjoco2/tasks/README.md) · [Episode format](data-format.md) · [Replay](replay.md)

## Start collection

From the project root, activate the simulation environment and run one launcher.

```bash
conda activate dexjoco2
python scripts/start_collection.py --task insert_usb
```

The launcher starts the Manus client, retargeting worker, Vive sender and Isaac.
It forwards collection options to `collect_data.py`. Use `--dry-run` to validate paths
and print the plan, or `--no-steamvr` to skip requesting SteamVR startup.
Check `outputs/launcher/` for logs. Closing Isaac or pressing Ctrl+C stops the
processes started by the launcher and leaves shared SteamVR running.

For practice, add `--no-record`. Use **Enable** and **Hold** to control following.
The task pauses at completion. If you already started the [input services](#manual-input-services),
use `python scripts/collect_data.py --task insert_usb` to avoid starting them twice.

## Record, save and reset

1. Wait for the required inputs. Right-hand tasks use the right side. Bimanual tasks require both.
2. Focus the Isaac window. Click **Start collection** or press the semicolon key.
3. After the two-second countdown, the fingers engage and settle. The controller binds the Vive origin again before recording frame zero.
4. After the first success, keep controlling the hands. Recording continues for at least one second of simulation time and ends at a complete action boundary. The recorder saves and resets automatically.
5. To abandon an attempt, press **R** or click **Reset**. Pausing, stopping, losing a required input or exiting also discards an unfinished recording. Start a fresh attempt after reconnecting.

The default task limit is 60 seconds of simulation time from reset, including engagement.
The wall-clock countdown and pauses do not advance simulation time. Only successful
demonstrations are published to the output directory.

**Save failures.** On `SAVE ERROR`, following stops and the next recording is blocked.
Check the path in `COLLECTION_SAVE_PARTIAL` and, if present, `save_error.json`.
A hidden `.partial` directory may hold incomplete data. Preserve it for diagnosis.
The recorder counts a save only after the [integrity checks](data-format.md#integrity-checks)
pass. Shutdown waits for pending writes and reports failed saves to the caller.
If a save times out or fails during validation, the background writer cannot
publish the episode later.
Fix the write error and reset before starting again.

## Recording options

| Option | Behavior |
| --- | --- |
| `--out-dir DIR` | Defaults to `outputs/<task>/demos/` |
| `--successes-needed N` | Exit after this process successfully saves N demos |
| `--record-rgb` | Record `ego`, `wrist_right` and `wrist_left` online, by default at 960 × 720 per camera. The default without this flag defers RGB to replay. |
| `--record-rgb --save-depth` | Also record camera depth in meters |
| `--physics-hz`, `--data-fps`, `--render-hz` | Defaults of 120 Hz physics, 30 Hz actions and observations, 30 Hz viewport |
| `--start-delay`, `--engage-duration` | Default countdown of 2 wall-clock seconds and finger engagement of 0.3 simulation seconds |
| `--post-success-seconds` | Minimum simulated time after success, default 1 s |
| `--no-haptics` | Disable glove vibration publishing while keeping tactile observations |
| `--no-tactile` | Disable tactile sensing, recording and glove feedback. Task contacts remain active. |
| `--debug` | Save additional packet and per-physics-step diagnostics |

Each default action spans four physics steps. The controller reads live PhysX state.
USD poses are synchronized before rendering. Videos follow simulation time, so when
`MANUS_PERF` reports `rtf` below 1, video playback looks faster than the live session.
Viewport previews, including task close-ups, are separate from recorded cameras.

## Layouts

Each launch selects a seed. Set `--seed N` to reproduce a sequence of resets with the
same configuration. Each reset samples placement, enabled relative slots, work surface
height (±5 cm) and physical properties. Related physical properties share a multiplier.
Starting a recording keeps the previewed configuration. Switches include
`--no-randomize-objects`, `--no-randomize-relative-layout`,
`--no-randomize-workspace-height` and `--no-randomize-physics`.

The tasks below draw between two layouts with equal probability by default.
Use `--layout-id 0` or `--layout-id 1` to fix the slot assignment. The other randomization
controls remain independent. Other tasks use layout 0.

| Task | Change in layout 1 |
| --- | --- |
| `pipette_transfer` | Swap the pipette and stand with the reaction beaker and stirrer. Keep the source beaker in the middle. |
| `cabinet_retrieval` | Swap the apple and corn, using the corn orientation for its new slot. |
| `weigh_boxes` | Swap the boxes. The bin keeps its slot. |
| `assembly` | Exchange peg and socket along world X while preserving height and orientation. |
| `microwave_cook` | Swap tongs and the bun plate along world Y. The bun moves with the plate toward the operator. The receiving plate stays in the oven. |
| `fold_glasses` | Exchange glasses and case along world Y. |
| `pick_bucket` | Exchange the basket and soda along world X. |
| `water_plant` | Swap the spray bottle and the target plant. The other plants keep their slots. |
| `click_mouse` | Swap mouse and pad along X, then offset the pad by −12.5 cm in X and −5 cm in Y for keyboard clearance. |

For a batch with a fixed layout, use a separate directory and replay that batch.

```bash
task=fold_glasses
python scripts/start_collection.py --task "$task" --layout-id 1 --successes-needed 50 \
  --out-dir "outputs/$task/layout1_demos"
python scripts/replay_data.py --task "$task" --input "outputs/$task/layout1_demos"
```

See `metadata.json` under `reset_recipe.layout` for `seed`, `layout_id` and `root_transforms`.

## Manual input services

For troubleshooting or switching tasks with shared services, use separate terminals.
Keep the worker and Isaac on the same Linux host for timestamp checks. The unified
launcher already runs these services.

### Vive

Start SteamVR and replace the serial selectors with unique substrings from the device list.

```bash
python scripts/teleop/send_vive_pose.py --list-devices
python scripts/teleop/send_vive_pose.py \
  --serial-contains RIGHT_SERIAL --second-serial-contains LEFT_SERIAL --quiet
```

The sender uses UDP `127.0.0.1:5012` at 90 Hz, right side first. Missing poses use NaN.
`--two-trackers` uses discovery order. For a remote sender configure `--host` and the
receiver's `--vive-host`. A lost required side stops following until you re-enable.

Engagement pairs the tracker pose with the measured canonical robot wrist. Translation
is scaled by 1.5 by default. Rotation at a fixed tracker origin keeps the wrist target
position fixed. The physical tracker may translate as the operator rotates their wrist.
Check both hands in each axis and finger before recording. Re-engage after changing the
tracker mounting or SteamVR origin. The UDP stream carries no origin reset event.

### Manus and Sharpa

Use the [official v1.2.0 setup](installation.md#teleoperation-hardware).
Run the client in the simulation environment and the worker in its SDK environment.
Standalone commands ignore `teleop.local.toml`. For a custom installation, export
`DEXJOCO2_SDK_ROOT` in all three terminals, including the collector.

```bash
# Terminal 1
python scripts/teleop/start_manus.py
```

```bash
# Terminal 2
conda run -n sharpa_retarget python -B -m dexjoco2.teleop.retarget_manus \
  --include-dir "${DEXJOCO2_SDK_ROOT:-third_party/sharpa-manus-sdk-1.2.0}/retargeting_alg_release_V5.0/include"
```

The client publishes skeletons on ZeroMQ port 2044. The worker publishes joint requests
on 6668. Use the [project client and worker](../third_party/README.md) to preserve UTC
timestamps and packet identity. In a third terminal run `python scripts/collect_data.py --task insert_usb`.

## Filters and tactile feedback

Input filtering defaults to `none`. Enable `--input-filter one-euro` to smooth requests.
The minimum cutoff defaults to 1.5 and the position, rotation and hand betas to 8,
1.5 and 0.5. Lower cutoff reduces stationary jitter. Higher beta reduces lag.
Hold, disconnect and reset clear filter history. SDK smoothing is independent.
Filtered captures also store `teleop_prefilter_action`. Replay uses saved requests directly.

With haptics enabled, Isaac publishes simulated fingertip normal forces in newtons on
port 2045. Compatible gloves convert force to vibration. The client uses **H** for motors,
**T** for feedback and **D** for force display. Pause, reset, disconnect and exit clear
feedback. Avoid multiple publishers. A sent message does not establish receipt.

`--tactile-method tacmap_li` selects the default Local-Interval TacMap. It searches
inward along pad normals, retaining intervals whose entry falls inside the local finger
bound. Exit depth may exceed this bound, up to a 15 mm search distance. At most 32
intersections are queried per part. Open surfaces and inconsistent normals may affect
the result. Use `--tactile-method tacmap` for the original CPD method.
Both store float32 depth in millimeters. The `--tactile-preview` display saturates at
5.15 mm without clipping the stored values.

See [finger tables](../assets/robots/README.md#tactile-maps), [timing and units](data-format.md)
and [inspection examples](../examples/README.md#inspect-an-episode) before [replay](replay.md).
