# Connect your model to the DexJoCo2 Leaderboard

Write a `policy.py` adapter to turn [observations](#3-read-the-observations)
into [robot actions](#4-return-actions). Compatible RGB and state models
can [load a LeRobot checkpoint directly](../examples/leaderboard/README.md#lerobot-checkpoint).
Scored runs require both single-arm and two-arm control.

## 1. Prepare your policy directory

Keep `policy.py`, modules, weights and preprocessing files together.
The sandbox mounts this directory read-only. Resolve paths relative to
`policy.py`, avoid symlinks and write logs elsewhere.

Install NumPy and your model dependencies in your policy environment.
The evaluator supplies the SDK and can [use a separate Python interpreter](#5-check-the-adapter).

## 2. Connect your inference code

This example holds the current pose so you can test the connection.
For your own policy, replace `return obs.state` with your model’s prediction.

```python
from pathlib import Path

from dexjoco2_common.leaderboard import Policy, serve


class ModelPolicy(Policy):
    def __init__(self):
        self.root = Path(__file__).resolve().parent
        # Load your model from self.root onto self.device.

    def reset(self, episode):
        pass

    def predict(self, obs):
        return obs.state


if __name__ == "__main__":
    serve(ModelPolicy)
```

| Method | When it runs | Typical use |
| --- | --- | --- |
| `__init__` | Once per [model instance](leaderboard.md#policy-lifetime) | Load weights on `self.device`. |
| `reset(episode)` | Before each episode | Clear history, queued actions and agent memory. The episode seed is `episode["policy_seed"]`. |
| `predict(obs)` | At each request | Apply training preprocessing and return actions. Include planning and [API calls](../examples/leaderboard/README.md#api-agents) here. |

Latency covers time in `predict`, including any first-call setup. Model
loading in `__init__` and episode reset are excluded. See [long predictions](#long-predictions)
for agents.

## 3. Read the observations

The SDK passes an `Observation` to `predict`. Treat its NumPy arrays as read-only.

| Field | What your model receives |
| --- | --- |
| `obs.instruction` | The task instruction as text |
| `obs.images` | RGB images keyed by camera name, each `uint8` with shape `(480, 640, 3)` |
| `obs.sides` | `("right",)` for one arm or `("right", "left")` for two |
| `obs.state` | Measured hand and wrist state, a flat `float32` array of 31 or 62 values |
| `obs.step` | Control step since the episode started, beginning at zero |

Every task provides `ego`. The wrist views `wrist_right` and `wrist_left`
depend on the task. For missing views, use the same padding or masks as in training.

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

Return a list or NumPy array of finite values, without a batch dimension.
Use `(D,)` for one action or `(N, D)` for a sequence at 30 Hz.
`D` is 31 for the right arm and 62 for both arms.

### State and action layout

Use absolute targets in the **DexJoCo2 LeRobot format**, in the same order
and units as `obs.state`.

| Values per side | Right arm slice | Left arm slice | Representation |
| --- | --- | --- | --- |
| 22 hand joints | `0:22` | `31:53` | Joint angles in radians |
| 3 wrist coordinates | `22:25` | `53:56` | x, y, z in meters |
| 6 wrist rotation values | `25:31` | `56:62` | First two rotation matrix columns, in order `R00, R10, R20, R01, R11, R21` |

Wrist coordinates use the midpoint between the arm bases as the origin,
with x forward, y left and z up. The simulator handles conversion to world
coordinates. Rotation columns must be nonzero and nonparallel.

For right-arm tasks, return only the first 31 values. If your model expects
62 inputs, mask or pad the inactive arm as in training.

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

**Sync** waits for your prediction and applies the first action at `obs.step`.
By default, the robot executes the whole sequence before the next request.
Set `feedback = True` to receive a new observation at every step.

**Real-Time Async** keeps the task clock running while you predict.

| Your output | When it takes effect |
| --- | --- |
| One untimed action, including a one-row array | At the first available control step. |
| [A full sequence](../examples/leaderboard/action_chunk_policy.py) | Starts at `obs.step`. The evaluator skips elapsed rows and blends overlapping plans. |
| [Streamed actions](../examples/leaderboard/async_policy.py) | `target_step` sets the first step. A higher `revision` replaces targets within the same response. |

If inference takes three steps, the robot starts at the fourth action of
a 30-step plan. A full plan lets the robot keep moving during the next
prediction. When the plan runs out, the robot holds its last target.

The episode outcome stands even if the final prediction is cancelled.
The report lists cancelled requests separately from completed predictions.

## 5. Check the adapter

From `dexjoco2/`, run the [interface check](leaderboard.md#3-check-your-policy),
then try a short simulation with the same options. For a separate policy
environment, add `--policy-python /path/to/env/bin/python` to both commands.

```bash
POLICY=/path/to/my_policy
MODE=sync

dexjoco2-leaderboard check-policy \
  --policy-dir "$POLICY" --mode "$MODE" --policy-device cuda:0

dexjoco2-leaderboard evaluate --debug-steps 12 \
  --policy-dir "$POLICY" --mode "$MODE" --policy-device cuda:0 \
  --output "outputs/leaderboard/adapter-check-$MODE"
```

Expect action dimensions **31 and 62** in the check and `debug_truncation`
at the simulation step limit. If the robot moves unexpectedly, check
the coordinate frame, joint order and normalization. Use a fresh output
directory when you change the adapter or [start a scored run](leaderboard.md#4-run-an-evaluation).

## Long predictions

In `--mode sync`, your agent can spend minutes planning in `predict`.
The SDK sends heartbeats automatically, even while an API call stalls.
To limit the wait, set a [prediction timeout](leaderboard.md#long-running-agents-and-timeouts)
or a deadline on the API request.
