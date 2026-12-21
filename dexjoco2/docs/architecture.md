# Runtime architecture

[Documentation](README.md) · [Collection](collection.md) · [Replay](replay.md) · [Data format](data-format.md)

## From input to episode

1. The application validates Vive and Manus input, applies wrist mapping, hand
   retargeting and filters, then forms a canonical wrist and hand request.
2. At each action boundary the collector freezes the observation and input
   snapshot. The executor solves arm IK and advances the physics steps. If IK
   fails it holds the last valid target and preserves the actual request.
3. The writer commits that pre-action observation, request and control state
   together. It stores the low-dimensional state after the last action separately.
4. Action replay restores layout and wrist calibration, runs initialization and
   solves IK again from the recorded wrist targets. State replay sets joint and
   object states directly for rendering, without IK or physics stepping.

## Module map

Paths are relative to [src/dexjoco2](../src/dexjoco2/).

| Module | Responsibility | Entry points |
| --- | --- | --- |
| `cli/` | Simulation commands | [demo.py](../src/dexjoco2/cli/demo.py), [run.py](../src/dexjoco2/cli/run.py), [collect.py](../src/dexjoco2/cli/collect.py), [replay.py](../src/dexjoco2/cli/replay.py) |
| `simulation/` | Scene lifecycle, physics, resets and calibration | [runtime.py](../src/dexjoco2/simulation/runtime.py), [camera_calibration.py](../src/dexjoco2/simulation/camera_calibration.py) |
| `robots/` | Joint order, FAAS mapping and wrist transforms | [panda_sharpa.py](../src/dexjoco2/robots/panda_sharpa.py), [kinematics.py](../src/dexjoco2/robots/kinematics.py) |
| `control/` | Request validation, IK and stepping | [executor.py](../src/dexjoco2/control/executor.py), [arm.py](../src/dexjoco2/control/arm.py) |
| `teleop/` | Devices, filtering, takeover and feedback | [launcher.py](../src/dexjoco2/teleop/launcher.py), [start_manus.py](../src/dexjoco2/teleop/start_manus.py), [send_vive_pose.py](../src/dexjoco2/teleop/send_vive_pose.py), [application.py](../src/dexjoco2/teleop/application.py), [loop.py](../src/dexjoco2/teleop/loop.py) |
| `protocols/` | Shared messages and decoding | [manus.py](../src/dexjoco2/protocols/manus.py) |
| `collection/` | Preparation, recording, tail, save and discard | [workflow.py](../src/dexjoco2/collection/workflow.py), [application.py](../src/dexjoco2/collection/application.py) |
| `replay/` | Execution, playback, rendering and reports | [runner.py](../src/dexjoco2/replay/runner.py), [state.py](../src/dexjoco2/replay/state.py), [export.py](../src/dexjoco2/replay/export.py) |
| `data/` | Schema, Zarr and video I/O | [schema.py](../src/dexjoco2/data/schema.py), [episode_reader.py](../src/dexjoco2/data/episode_reader.py), [episode_writer.py](../src/dexjoco2/data/episode_writer.py) |
| `tasks/` | Scenes, observations and task rules | [Registry](../src/dexjoco2/tasks/__init__.py), [EpisodeTask](../src/dexjoco2/tasks/protocol.py) |
| `sensors/` | Tactile deformation and contact forces | [sharpa_tactile.py](../src/dexjoco2/sensors/sharpa_tactile.py), [TacMap sources and changes](../src/dexjoco2/sensors/tacmap_sensor/SOURCE.md) |
| `randomization/` | Placement, height and reset recipes | [layout.py](../src/dexjoco2/randomization/layout.py) |
| `viewer/` | Operator panels, close-ups and viewport recording | [workspace.py](../src/dexjoco2/viewer/workspace.py) |

[paths.py](../src/dexjoco2/paths.py) resolves [resource paths](installation.md#resource-paths).

The [simulation package](../pyproject.toml) and [training package](../tools/pyproject.toml)
share [sensor timing checks](../tools/dexjoco2_common/timing.py) and the
[tactile image transform](../tools/dexjoco2_common/tacmap_image.py).

## Implementation boundaries

- [Scripts](README.md#command-reference) parse arguments. Applications own devices,
  cameras, scenes and feedback. The workflow manages episode state and background
  saves. [The step protocol](../src/dexjoco2/control/protocol.py) assigns a single owner for simulation stepping.
- Control has no hardware or storage responsibilities. The data and protocol
  modules support offline use. Applications pass fields and comparison tolerances
  from `tasks.load_task_config()` to readers, writers and replay.
- In a [task](../src/dexjoco2/tasks/README.md#adding-or-changing-a-task),
  `env.py` manages lifecycle and observations, `state.py` evaluates rules and
  optional `mechanism.py` and `visuals.py` implement motion and display.
  Setting `task.tactile=None` leaves physics and success checks active.
- Collection, action replay and policy evaluation use the registered tasks and
  the same [live object pose checks](../src/dexjoco2/simulation/poses.py).
  Quaternion norm errors up to `8e-7` are left unchanged. Larger errors up to
  `1e-4` are normalized before task calculations. Nonfinite poses and larger
  errors are rejected. Recorded poses and requested actions retain their
  separate `1e-6` unit-quaternion check.
- Update field declarations, readers, writers and the [format guide](data-format.md)
  together. Keep view groups and calibration overrides in [cameras.toml](../src/dexjoco2/simulation/cameras.toml).
  The collector loads the hand schema from the local [Sharpa SDK](../third_party/README.md).
  Run `python tools/teleop/generate_manus_proto.py` with system `protoc` only
  when changing DexJoCo2's own wire extensions.
