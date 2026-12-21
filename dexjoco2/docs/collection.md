# Collect demonstrations

[Installation](installation.md#teleoperation-hardware) · [Tasks](../src/dexjoco2/tasks/README.md) · [Episode format](data-format.md) · [Replay](replay.md)

## Start collection

After [setting up the gloves and trackers](installation.md#teleoperation-hardware),
run the following commands from `dexjoco2/`.

```bash
conda activate dexjoco2
python scripts/start_collection.py --task insert_usb
```

The launcher starts Isaac Sim and connects the Vive trackers to the robot wrists
and the Manus gloves to the fingers. For practice, add `--no-record`. Click
**Enable** to follow your movements and **Hold** to pause tracking.
The task pauses at completion.

Use `--dry-run` to check paths and preview commands, or `--no-steamvr` if you
manage SteamVR yourself. Logs are in `outputs/launcher/`. Close Isaac Sim or
press Ctrl+C to stop collection. SteamVR stays open.

## Record, save and reset

1. Wait for the required inputs. Right-hand tasks use the right side. Bimanual tasks require both.
2. Focus the Isaac window. Click **Start collection** or press the semicolon key.
3. Hold your starting pose through the two-second countdown and while the fingers settle. Recording starts from this wrist position.
4. When the task succeeds, keep controlling the hands until the recorder saves and resets automatically. This takes at least one second of simulation time.
5. To abandon an attempt, press **R** or click **Reset**. Pausing, stopping, losing a required input or exiting also discards an unfinished recording. Start a fresh attempt after reconnecting.

The default task limit is 60 seconds of simulation time from reset, including the time for the fingers to settle.
The countdown and pauses do not advance simulation time. Successful demonstrations
are saved under `outputs/<task>/demos/`.

**Save failures.** On `SAVE ERROR`, tracking and recording stop. Check the path
in `COLLECTION_SAVE_PARTIAL` and look for `save_error.json`. Keep any hidden
`.partial` directory for diagnosis. Its contents may be incomplete.
Fix the [save error](data-format.md#integrity-checks) and reset before recording again.

## Recording options

| Option | Behavior |
| --- | --- |
| `--out-dir DIR` | Defaults to `outputs/<task>/demos/` |
| `--successes-needed N` | Exit after saving N demonstrations |
| `--record-rgb` | Record the ego and two wrist cameras during collection at 960 × 720 by default. Otherwise, render RGB during replay. |
| `--record-rgb --save-depth` | Also record camera depth in meters |
| `--physics-hz`, `--data-fps`, `--render-hz` | Defaults of 120 Hz physics, 30 Hz actions and observations, 30 Hz viewport |
| `--start-delay`, `--engage-duration` | Default countdown of 2 wall-clock seconds and finger engagement of 0.3 simulation seconds |
| `--post-success-seconds` | Minimum simulated time after success, default 1 s |
| `--no-haptics` | Disable glove vibration publishing while keeping tactile observations |
| `--no-tactile` | Disable tactile sensing, recording and glove feedback. Task contacts remain active. |
| `--debug` | Save additional packet and per-physics-step diagnostics |

Videos follow simulation time. If the simulator runs slower than real time
(`rtf` below 1 in `MANUS_PERF`), playback looks faster than the live session.
The recordings exclude viewport previews such as task close-ups.

## Layouts

Each reset can change object placement, layout, work surface height (±5 cm) and
physical properties. Starting a recording keeps the layout you see in the preview.
Use `--seed N` to repeat a sequence of resets with the same configuration.
To keep parts of the scene fixed, use
`--no-randomize-objects`, `--no-randomize-relative-layout`,
`--no-randomize-workspace-height` and `--no-randomize-physics`.

For the tasks below, each layout is equally likely. Use `--layout-id 0` or
`--layout-id 1` to fix the layout while keeping other variations. Other tasks use layout 0.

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

To troubleshoot a device or keep it connected while switching tasks, start
each service in a separate terminal. Use `scripts/collect_data.py` to record
with these services. The [standard launcher](#start-collection) starts its own.

### Vive

Start SteamVR and replace the serial selectors with unique substrings from the device list.

```bash
python scripts/teleop/send_vive_pose.py --list-devices
python scripts/teleop/send_vive_pose.py \
  --serial-contains RIGHT_SERIAL --second-serial-contains LEFT_SERIAL --quiet
```

The sender streams poses to `127.0.0.1:5012` over UDP. For a remote sender,
set `--host` on the sender and `--vive-host` on the collector. If a required
tracker disconnects, reconnect it and enable tracking again.

When you enable tracking, the current tracker pose becomes the reference for
the robot wrist. By default, moving the tracker 1 cm moves the wrist target 1.5 cm.
Check each axis and finger before recording. Re-enable tracking after moving the
tracker mount or resetting the SteamVR origin.

### Manus and Sharpa

The Manus client reads glove poses. The [retargeting worker](installation.md#set-up-hand-retargeting)
converts those poses into joint targets for the simulated hands. Run it on the
same Linux host as Isaac Sim for timestamp checks. For a custom SDK location,
export `DEXJOCO2_SDK_ROOT` in all three terminals. These commands ignore `teleop.local.toml`.

```bash
# Terminal 1
conda activate dexjoco2
python scripts/teleop/start_manus.py
```

```bash
# Terminal 2
conda run -n sharpa_retarget python -B -m dexjoco2.teleop.retarget_manus \
  --include-dir "${DEXJOCO2_SDK_ROOT:-third_party/sharpa-manus-sdk-1.2.0}/retargeting_alg_release_V5.0/include"
```

Once the client and worker are running, start collection in another terminal.

```bash
# Terminal 3
conda activate dexjoco2
python scripts/collect_data.py --task insert_usb
```

For connection problems, check ZeroMQ ports 2044 (glove poses) and 6668 (joint targets).

## Filters and tactile feedback

If the robot jitters while you hold still, try `--input-filter one-euro`.
Lower the minimum cutoff for more smoothing or raise beta to reduce lag.
The default cutoff is 1.5. The default beta values are 8 for position, 1.5 for
rotation and 0.5 for fingers. Replay uses the recorded actions with filtering already applied.

With haptics enabled, Isaac publishes simulated fingertip normal forces in newtons on
port 2045. Compatible gloves convert force to vibration. The client uses **H** for motors,
**T** for feedback and **D** for force display. Pause, reset, disconnect and exit clear
feedback. Use only one source of glove feedback at a time.

The default `--tactile-method tacmap_li` measures fingertip deformation using
[local finger bounds](../assets/robots/README.md#tactile-maps). Choose
`--tactile-method tacmap` to reproduce the original method. Both save depth in
millimeters. The `--tactile-preview` display saturates at 5.15 mm while the
[recorded maps](data-format.md#tactile-and-glove-feedback) retain the full values.
