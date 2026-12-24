# Connect your model to the DexJoCo2 Leaderboard

Use the Policy SDK to run your existing model or agent in the DexJoCo2
simulator. Your policy receives observations and returns robot actions.
The evaluator runs the tasks, schedules the actions and scores each attempt.

You can [load a LeRobot checkpoint directly](../examples/leaderboard/README.md#lerobot-checkpoint)
if it uses RGB and robot state with the [layout below](#state-and-action-layout).
For tactile inputs, custom preprocessing or a different model interface,
write a `policy.py` adapter. Scored runs require the same system to handle
both single-arm and two-arm tasks.

## 1. Prepare your policy directory

Put `policy.py`, local modules, weights, configuration and preprocessing
files in one directory. The sandbox mounts it read-only. Resolve paths
relative to `policy.py`, avoid symlinks and save logs and results elsewhere.

Use a Python environment with NumPy and your model's dependencies. The
evaluator makes the SDK available when it starts your policy. You can keep
your model and simulator in separate environments.

## 2. Connect your inference code

Copy this template into `policy.py`. It holds the current pose so you can
check the connection. **Replace `return obs.state` with your model's prediction
before evaluating it.**

```python
from pathlib import Path

from dexjoco2_common.leaderboard import Policy, serve


class ModelPolicy(Policy):
    def __init__(self):
        self.root = Path(__file__).resolve().parent
        # Load your model and preprocessing files from self.root.
        # Use self.device for inference.

    def reset(self, episode):
        # Clear observation history, pending actions and agent memory.
        pass

    def predict(self, obs):
        # Preprocess obs, run inference and return absolute targets.
        return obs.state


if __name__ == "__main__":
    serve(ModelPolicy)
```

Both Sync and Real-Time Async reuse one policy instance per
simulator slot, even when switching tasks. Load weights in `__init__`.
The evaluator calls `reset` before every episode. Clear observation history,
cached actions, recurrent state and agent memory there. Use
`episode["policy_seed"]` to seed your inference libraries. Stateless
policies can omit `reset`.

In Async, the evaluator pauses the policy process group between episodes.
If the last prediction is still running after a 100 ms grace period, the
evaluator terminates the process without calling `end` and starts a new
instance for the next episode. Each episode gets a
new session, action schedule, tactile history and latency counters. Model
loading and reset time are excluded from inference latency. The first
prediction of every episode counts, including any lazy initialization.

In `predict`, apply the same image processing, tokenization and normalization
you used during training. Make any [external API calls](../examples/leaderboard/README.md#api-agents)
during prediction so their latency counts.

### Long predictions

`serve` sends heartbeats automatically while `predict` runs, including
between streamed actions. By default it sends one every 30 seconds and the
evaluator allows 300 seconds of silence. You can spend minutes planning in
Sync without changing your adapter. Heartbeats leave the simulation clock,
action queue and measured inference latency unchanged.

The heartbeat thread needs Python execution time. If a native operation
holds the GIL for several minutes, increase the silence limit. If a remote
call stalls while the thread keeps running, only a separate deadline on
the call or [the prediction](leaderboard.md#long-running-agents-and-timeouts)
will stop it. Put planning in `predict` and reserve `reset` for episode setup.

Custom protocol implementations can send a JSON frame with `type` set to
`heartbeat`, the current `protocol` and `session`, and `observation_step`
equal to the request's `step`. Use the interval in
`DEXJOCO_HEARTBEAT_INTERVAL_S` (zero disables heartbeats). These frames
do not consume the streamed action allowance.

## 3. Read the observations

The SDK passes an `Observation` to `predict`. Treat its NumPy arrays as read-only.

| Field | What your model receives |
| --- | --- |
| `obs.instruction` | The task instruction as text |
| `obs.images` | RGB images keyed by camera name, each `uint8` with shape `(480, 640, 3)` |
| `obs.sides` | `("right",)` for one arm or `("right", "left")` for two |
| `obs.state` | Measured hand and wrist state, a flat `float32` array of 31 or 62 values |
| `obs.step` | Control step since the episode started, beginning at zero |

Every task provides `ego`. Read `wrist_right` and `wrist_left` only when
present. If your model expects a fixed set of cameras, apply the same
missing-view padding or masks you used in training.

### Optional tactile inputs

[Enable the sensors your policy uses](leaderboard.md#if-your-policy-uses-touch).
Disabled inputs are `None`. In the shapes below, `T` is the number of samples
for that sensor and `S` is the number of active arms.

| Field | Shape | Values |
| --- | --- | --- |
| `obs.finger_wrench` | `(T, S, 5, 6)` | `float32` fingertip forces (Fx, Fy, Fz in N) and torques (Tx, Ty, Tz in N·m) in each pad's local frame |
| `obs.deform_map` | `(T, S, 5, 240, 240)` | `uint8` grayscale as in DexJoCo2 LeRobot, or `float32` millimeters with `--deform-format mm` |

Finger order is thumb, index, middle, ring, pinky. At 30, 60 or 120 Hz, each
30 Hz control interval contains 1, 2 or 4 samples respectively. Async can
deliver several intervals together. Read each sensor's own time dimension.

Use `obs.sample_valid[name]` to exclude padding at reset. `obs.sample_ticks[name]`
gives the 120 Hz physics ticks, and `obs.fresh[name]` marks fresh contact
reports per fingertip. The sensor names are `finger_wrench` and `deform_map`.

## 4. Return actions

Return one action with shape `(D,)` or a sequence with shape `(N, D)`, one
row per 30 Hz control step. `D` is 31 for one arm and 62 for two.
Remove the batch dimension and return a NumPy array or list of finite numbers.

### State and action layout

Return actions in the **DexJoCo2 LeRobot dataset format**. Actions follow
the same order as `obs.state` and specify absolute targets in physical units.
If your inference pipeline already returns this format, use its output directly.

| Values per side | Right arm slice | Left arm slice | Representation |
| --- | --- | --- | --- |
| 22 hand joints | `0:22` | `31:53` | Joint angles in radians |
| 3 wrist coordinates | `22:25` | `53:56` | x, y, z in meters |
| 6 wrist rotation values | `25:31` | `56:62` | First two rotation matrix columns, in order `R00, R10, R20, R01, R11, R21` |

Return the wrist position and orientation in the same frame as `obs.state`.
Its origin is midway between the two arm bases, with x forward, y left and
z up, even on single-arm tasks. **The simulator automatically converts wrist
targets from this frame to world coordinates.**

The two rotation columns must be nonzero and nonparallel. On right-arm tasks,
return only the first 31 values. If your model always expects 62 inputs,
apply the same mask or padding for the inactive arm that you used in training.

<details>
<summary>Hand joint order within each 31-value block</summary>

| Indices | Finger | Joints in order |
| --- | --- | --- |
| 0–3 | Thumb | CMC_FE, CMC_AA, MCP_FE, IP |
| 4–7 | Index | MCP_AA, MCP_FE, PIP, DIP |
| 8–11 | Middle | MCP_AA, MCP_FE, PIP, DIP |
| 12–15 | Ring | MCP_AA, MCP_FE, PIP, DIP |
| 16–19 | Pinky | MCP_AA, MCP_FE, PIP, DIP |
| 20 | Pinky | CMC |
| 21 | Thumb | MCP_AA |

</details>

### Action timing

In **Sync**, the simulator waits for the policy. The first action applies
to the current step. By default the evaluator uses the entire sequence
before requesting another one.

In **Real-Time Async**, the evaluator uses the DexJoCo 1 OpenPI scheduling
rule for every policy. Return all predicted rows together. Keeping an action
queue inside `predict` hides those rows from the evaluator.

1. The evaluator sends the latest observation at step zero. Only one request
   can run at a time. New camera frames never cancel a running inference.
2. A sequence of `H` actions starts at `obs.step`. The response becomes
   available after the measured latency rounded up to 30 Hz steps, with
   a minimum delay of one step. The evaluator skips rows whose steps have
   passed. If the entire sequence expires, it contributes no targets.
3. The evaluator blends each contiguous overlap with the previous plan.
   For an overlap of `L` steps, the new weight increases from `1/(L+1)` to
   `L/(L+1)`. Finger joints and wrist positions use linear interpolation.
   Wrist rotations follow the shortest arc on SO(3), separately for each
   arm. The remainder of the new plan is appended.
4. Once the request finishes, the evaluator requests a new plan when fewer
   than `0.8 × H` consecutive targets remain, including the current step.
   It continues executing scheduled targets while the next request runs.
   An empty slot holds the last target, or the reset target at startup.

For example, a 30-step prediction at step 0 covers steps 0–29. With a
three-step delay, execution starts at row 3 (zero-based). At step 6 there
are 24 targets left. At step 7 there are 23, so the evaluator sends the
latest observation. If the next response arrives at step 10, it blends
steps 10–29 and adds steps 30–36. Use `obs.step` to track elapsed time.

An untimed **single action** (including a one-row array) applies at the
first available control step. The evaluator can request another as soon
as the channel is free. This keeps single-step policies usable with delay.

For streaming, `ActionChunk(target_step=...)` sets the absolute start
step explicitly. Within one response, a higher `revision` replaces earlier
targets for the same steps. The horizon spans all parts of that response.
Across observations, overlapping targets blend even when the revisions
match. The `feedback` flag only affects Sync request frequency.

The Async report counts expired rows and pairwise blends separately.
Action age uses the most recent observation contributing to each scheduled
target. Latency statistics cover completed predictions. When the evaluator
cancels a final request, the report lists `cancelled_requests` and
`cancelled_s` separately. The latter measures time spent on those requests
up to episode end. Streamed actions already applied still count.

## 5. Check the adapter

After [setting up the evaluator](leaderboard.md#1-prepare-the-environment),
run these commands from `dexjoco2/`. Set `POLICY` to your policy directory
and `MODE` to `sync` or `real_time_async`. If your model uses another Python
environment, add `--policy-python /path/to/env/bin/python` to both commands.
Keep the same sensor and API options throughout.

```bash
POLICY=/path/to/my_policy
MODE=sync

dexjoco2-leaderboard check-policy \
  --policy-dir "$POLICY" --mode "$MODE" --policy-device cuda:0
```

Look for two successful checks with action dimensions **31 and 62**.
This checks the interface with synthetic observations. It cannot detect an
incorrect coordinate frame, joint order or normalization.

Run a short simulation with your own policy before starting a scored run.
Choose a new output directory each time you change the adapter.

```bash
dexjoco2-leaderboard evaluate --debug-steps 12 \
  --policy-dir "$POLICY" --mode "$MODE" --policy-device cuda:0 \
  --output "outputs/leaderboard/adapter-check-$MODE"
```

`debug_truncation` is expected at the step limit. Check for policy errors
in the output directory, then [run a scored evaluation](leaderboard.md#4-run-an-evaluation).
