# Native episode format

[Collection](collection.md) · [Replay](replay.md) · [Raw dataset](https://huggingface.co/datasets/DexJoCo/DexJoCo2-Raw) · [Reader example](#read-an-episode)

An episode stores **T pre-action observations and T requests**, followed by one
low-dimensional observation after the last request. Use the metadata alongside the
arrays. The field definitions live in [schema.py](../src/dexjoco2/data/schema.py)
and each task's `config.py`.

## Storage

```text
episode/
  metadata.json
  episode.zarr/
    data/
      action
      timestamp
      observation/
      task/
      teleop/
      depths/<camera>
    initialization/
    diagnostics/
      controller/
      device/
      replay/
    final_observation/
      timestamp
      observation/
      task/
  videos/
    ego.mp4
    wrist_right.mp4
    wrist_left.mp4
```

Each Zarr 2 store contains one episode. Numeric arrays use lossless Blosc Zstd
compression. `metadata.json` holds `frames`, `features`, task and camera configuration,
recording settings, quality information and identifiers. Read it as the authoritative
metadata. An episode needs its metadata, Zarr store and all declared video files.
Ignore hidden `.partial` directories.

## Integrity checks

Before publishing an episode, the writer checks the stored array shapes, reads
the chunks and verifies each encoder's exit status. Both the writer and
`ReplayEpisode` check simulation time against the duration of each action,
including the last interval up to the final observation. They decode the
declared RGB and preview streams to verify resolution, frame count and frame
timing at the recorded `data_fps`. Opening a long episode can therefore take
time. Deferred RGB capture requires no RGB files.

The writer stores dense arrays, including chunks whose values are all zero.
Missing or unreadable chunks are errors, even when Zarr would return a fill
value. The error identifies the array, chunk and affected rows. Tactile maps
and finger wrenches must be finite. The rules for invalid depth pixels and
missing device samples remain separate.

## Timing

```text
O[0] --action[0]--> O[1] --action[1]--> ... --action[T-1]--> O[T]
```

At index `i`, RGB, depth and the numeric observation precede `action[i]`.
`diagnostics/controller/arm_following_after_action[i]` describes the controller
after that request. Time is in seconds.

| Clock | Meaning |
| --- | --- |
| `data/timestamp` | Float64 elapsed simulation time from row zero, derived from physics steps |
| `data/observation/sim_time` | Absolute simulation time, including the preparation offset |
| `contact_sim_time` and `tactile_sim_time` | Actual sample times on the same simulation clock |
| Device timestamps | UTC or host monotonic time. Keep separate from simulation time. |

`physics_hz` is an integer multiple of `data_fps`. At 120 Hz and 30 Hz, one request
normally covers four steps. Use adjacent timestamps for actual durations and
`final_observation/timestamp` for the final interval. Sensor timestamps must be
finite, nondecreasing and no later than the observation. A cached sample can
precede the first recorded action.

`final_observation` has no T dimension. It contains the end timestamp, simulation
time, wrists, joints, available object states and final task fields. Debug playback
may add replay diagnostics. Use this observation as the last low-dimensional
successor. There is no extra training action or terminal image, depth or tactile frame.

## Action and frames

`data/action` has shape `(T,58)` and dtype float64. Its rows contain requests
after retargeting and enabled input filtering. Measured state is stored separately.

| Right slice | Left slice | Request |
| --- | --- | --- |
| `0:3` | `29:32` | Canonical wrist world position, xyz in meters |
| `3:7` | `32:36` | Canonical wrist world orientation, unit quaternion wxyz |
| `7:29` | `36:58` | 22 hand joint targets in radians |

`operation_mode` is `single_right` or `bimanual`. Both keep the same two-sided
storage layout. In a right-hand task the left side holds its target. Use
`active_sides` from the reader when assessing tracking.

The canonical wrist origin is at `hand_wrist`. Its axes are −flange Y, flange X
(toward the palm) and flange Z (along the extended fingers). On the first step of
each action Lula solves for this wrist using the measured seven arm joints as the
initial guess. Subsequent steps hold the target. Failed IK retains the previous
valid arm target. The saved request can therefore differ from the achieved pose.

`robot_frames.sides` records base and wrist transforms, calibration sources and
kinematics file hashes. For the [joint mapping](../src/dexjoco2/robots/panda_sharpa.py)
use the metadata fields below.

| Field | Ordering |
| --- | --- |
| `hand_joint_names` | 22 storage columns per side in ascending Sharpa to FAAS slot order |
| `hand_slot_ids` | Slot identifiers for those columns, distinct from array indices |
| `robot_joint_names` | Seven Panda joints followed by the 22 hand joints |
| `articulation_joint_names` | Native simulator DOF order. Map it by name to storage columns. |

## Observations

Paths below are relative to `data/observation/`. The two sides are right, then left.
N is the number of tracked objects. Task-specific signals such as door angles,
button travel or liquid volume are under `data/task/`. See the task's `DATA_FIELDS`
and the episode's `features` for actual names, shapes and units.

| Field | Shape and type | Meaning |
| --- | --- | --- |
| `sim_time` | (T,) float64 | Simulation seconds |
| `wrist_pose` | (T,2,7) float32 | Measured world xyz in meters and wxyz |
| `robot_joint_position` | (T,2,29) float32 | Measured angles in rad |
| `robot_joint_velocity` | (T,2,29) float32 | Angular velocity in rad/s |
| `object_pose` | (T,N,7) float32 | World xyz and wxyz in `object_pose_paths` order |
| `object_velocity` | (T,N,6) float32 | Linear xyz in m/s and angular xyz in rad/s |

`initial_object_poses` in metadata contains initial references. Use the observations
for live state. Task internals and object ground truth may be unavailable to a policy
outside the simulator.

## RGB, depth and calibration

The three cameras are `ego`, `wrist_right` and `wrist_left`. A demonstration with
`rgb_capture=deferred_to_replay` stores calibration without online RGB. Use
`--record-rgb` for online capture. Optional `data/depths/<camera>` stores
(T,H,W) float32 optical-axis depth in meters, one frame per chunk. Select valid
samples with `isfinite(depth) & (depth > 0)`. Preview MP4 files are for display.
See `preview_videos` for their settings.

`camera_configuration` records resolution [W,H], projection, intrinsics, aperture,
clipping, focus and parent transforms. USD camera axes are X right, Y up and
−Z forward. Image pixels use X right and Y down. Matrices transform local column
vectors to world coordinates. For the wrist cameras use

```text
T_world_camera = T_world_wrist @ inverse(T_link7_wrist) @ T_link7_camera
```

`ReplayEpisode.camera_pose(row)` returns xyz and wxyz for ego, right and left.
A computable terminal pose does not imply a terminal video frame.

## Tactile and glove feedback

When `metadata.tactile` is null the following five observation arrays are omitted.
When enabled all five are required.

| Field | Shape and type | Meaning |
| --- | --- | --- |
| `tactile` | (T,2,5,H,W) float32 | Pad deformation depth in mm, full resolution 240 × 240 |
| `finger_wrench` | (T,2,5,6) float32 | Local Fx, Fy, Fz in N and Tx, Ty, Tz in N·m about each elastomer link origin |
| `contact_report_fresh` | (T,2,5) bool | Whether all tracked contact pairs for that pad have current solver samples |
| `contact_sim_time` | (T,) float64 | Contact aggregation time |
| `tactile_sim_time` | (T,) float64 | Tactile map sampling time |

A false freshness flag can indicate a cached load. The tactile metadata includes
finger order, pad paths, resolution, method, depth parameters and finger bounds.
The sensor queries explicit meshes in the scene's `tactile:meshes` relationship.
Reads at the same simulation time reuse the cached map. Reset invalidates it.
Contact material properties stay active when the sensor is disabled.
See [collection settings](collection.md#filters-and-tactile-feedback).

With feedback enabled, `diagnostics/device/haptic_force_published` stores the most
recent transmitted force (T,2,5) float32 in N. `haptic_publish_time` is a float64
monotonic host time, NaN before the first publication. Neither field records receipt.

## Teleoperation and diagnostics

Collection saves the source snapshot for each accepted request in `data/teleop/`.
These fields are available independently of debug recording.

| Field | Shape and type | Meaning |
| --- | --- | --- |
| `glove_node_pose` | (T,2,25,7) float64 | SDK nodes in root-relative xyz and wxyz, missing side NaN |
| `glove_node_pose_valid` | (T,2) bool | Validity per hand |
| `hand_source_stamp` | (T,2,2) int64 | UTC Unix seconds and nanoseconds with millisecond source precision. Missing pair [−1,−1]. |
| `vive_pose` | (T,2,4,4) float64 | OpenVR device-to-absolute transform, translation in meters, missing side NaN |
| `vive_receive_time` | (T,) float64 | Local monotonic reception time |
| `teleop_prefilter_action` | (T,58) float64 | Retargeted request before optional input smoothing, saved only when filtering is enabled |

For SDK nodes, `C = Ry(−π/2)`, `p = C @ inverse(R_root) @ (p_node - p_root)`
and `R = C @ inverse(R_root) @ R_node @ inverse(C)`. The SDK order is preserved.
The client may repeat the last node to fill 25 slots. Anatomical names and topology
are unavailable. See `teleop.vive.calibration` for the tracker start frame, wrist
start, axis mapping and scale.

Diagnostics can include `controller/arm_following_after_action` (T,2) bool even
without debug. With debug, `controller/physics_joint_command` has shape (T,K,2,29)
and dtype float64. Use `physics_step_count` to exclude padding within the K steps.
Debug logs also capture packet details and controller timing. Replay debug describes
the replay itself and cannot recover unsaved device packets.

## Initialization and outcome

The `reset_recipe` holds scene layout and task initialization. Its layout includes the
seed, reset index, layout ID, work surface, root transforms and actual physical values.
Root transforms include the work surface offset. Recorded physics includes parameter
groups, coefficients, contact materials and mass and inertia readback where applicable.
Recorded root transforms must be rigid. Task poses must contain three coordinates
and a unit quaternion. Differences in valid mechanism settings are reported as
warnings during replay.

The P preparation steps precede row zero. The `initialization/` arrays are
`request_action` (P,58) float64, `request_arm_update` (P,2) bool,
`request_hand_blend` (P,2) float64 in [0,1] and `request_sim_time` (P,) float64.
Steps, including the transition to row zero, are spaced by `1/physics_hz`.
Action replay executes these requests. Recorded exact IK inputs support diagnostics.

Metadata stores `success`, `success_sim_time` and `end_reason` for the episode.
`ending_flags()` derives length-T flags with an ending only on the last row.
`success` and `task_failure` are terminal reasons. `time_limit`, `source_horizon`
and `physics_error` indicate truncation. A terminal episode can therefore be unsuccessful.
`success_location` is absent on failure and otherwise locates the action and first
successful observation, which may be the final state. Inspect [replay validation](replay.md#read-the-report)
separately from the outcome and file status.

## Read an episode

Install the [offline dependencies](installation.md#offline-data-tools) and set
`path` to a local store. The reader exposes numeric arrays by field name.
Raw Zarr access uses full paths such as `data/observation/wrist_pose`.

```python
from pathlib import Path
from dexjoco2.data.metadata import read_metadata
from dexjoco2.data.episode_reader import ReplayEpisode
from dexjoco2.tasks import load_task_config

path = Path("outputs/insert_usb/demos/example/episode.zarr")
meta = read_metadata(path)
config = load_task_config(meta["task_name"])
episode = ReplayEpisode(path, meta["task_name"],
                        task_fields=config.DATA_FIELDS,
                        comparison_fields=tuple(config.REPLAY_TOLERANCES))

print(episode.frames, episode.active_sides, episode.success_location)
action = episode.action[0]
wrist = episode.data["wrist_pose"][0]
last_wrist = episode.final["wrist_pose"][()]
seconds = episode.durations
flags = episode.ending_flags()
if "ego" in episode.depths:
    depth = episode.depth("ego", 0)
```

The [inspection script](../examples/inspect_episode.py) can also decode and count
videos. For training, pair requests and observations from the same execution.
A replay can diverge from its source even when both succeed. Keep preparation,
final state and diagnostic arrays separate from action labels.
