# DexJoCo2 Leaderboard

Use the offline tools to generate paired evaluation cases, inspect the policy
interface and recompute scores from completed runs. Simulator integration and
official ranking are still in development. Existing training commands continue
to use their own evaluation loop.

## Run offline

From `dexjoco2/`, use Python 3.11 or 3.12. The commands below use only the
standard library. Both packages also expose `python -m dexjoco2_common.leaderboard`
after installation.

```bash
python -m tools.dexjoco2_common.leaderboard check
python -m tools.dexjoco2_common.leaderboard example
mkdir -p outputs/leaderboard
python -m tools.dexjoco2_common.leaderboard manifest --mode sync > outputs/leaderboard/sync.jsonl
python -m tools.dexjoco2_common.leaderboard verify-manifest --mode sync outputs/leaderboard/sync.jsonl
python -m tools.dexjoco2_common.leaderboard manifest --mode real_time_async > outputs/leaderboard/real_time_async.jsonl
python -m pytest -q tests/test_leaderboard.py
```

`check` validates the bundled data, rederives the time limits and checks the case
sets across modes. `example` emits a synthetic policy exchange, run declaration and
one result for format inspection. The example action illustrates the layout only.
These commands do not run a policy or claim an official result.

Use repeated `--task insert_usb --task cabinet_retrieval` options on `manifest` for a
small integration test. A partition uses zero-based `--shard 0 --shards 4`.
Both members of each pair stay together. Supply every partition to
`verify-manifest` or `score`, in any order. Partial sets cannot produce scores.

## Frozen inputs

The [rules](../tools/dexjoco2_common/leaderboard/resources/rules.json),
[catalog](../tools/dexjoco2_common/leaderboard/resources/catalog.json) and
[alternate instructions](../tools/dexjoco2_common/leaderboard/resources/instructions.json)
determine the [suite fingerprint](../tools/dexjoco2_common/leaderboard/resources/suite.sha256).
It covers the per-task fixture digests, current scene hashes, native task and
sensor implementation, asset inventory, camera constraints and generator identifier.
The native baseline is commit `64cfa412579f8df27b1a854cd54721b02660f2f0`,
Isaac Sim 5.1.0 and Isaac Lab 2.3.2.post1. A changed evaluation surface needs a
new release and new manifest regression vectors.

- Each board contains 18 tasks × 3 official seeds × 25 pairs × 2 conditions.
  Public seeds in block order are `2741`, `5189` and `9323`.
- For separate official verification, supply `--private-seeds FILE` to the same
  commands. This local JSON array contains three distinct uint32 values disjoint
  from the public seeds. Keep the file, private manifests and detailed results
  on the evaluator. The suite identifier changes with the ordered seeds.
- Standard uses the canonical English instruction and standard rendering.
  Randomized selects an alternate instruction and enables object, workspace,
  background, lighting and export camera randomization. Pass the visual seed and
  fixture ID to the [replay randomizers](../src/dexjoco2/replay/randomization.py).
  The cabinet visibility sensor retains its original frustum and surface samples.
- Both conditions use the same native `task-default` initialization, physics and
  policy seeds. Sample the work surface, relative layout, object transforms and
  applicable physics parameters once per recipe. Changing mode, task order,
  worker assignment or retry count cannot affect the seeds.
- [Manifest generation](../tools/dexjoco2_common/leaderboard/manifest.py) derives
  unsigned 32-bit seeds from the first eight hexadecimal SHA-256 digits of a
  domain-separated JSON array. Within each task, cycle a deterministic permutation
  of the ten variants across 75 positions. Assign each block of 25 in the order
  of its language seeds. Each variant occurs 2–3 times per seed and 7–8 times overall.
- The manifest is evaluator input. Send only the allowlisted policy messages.
  Public seeds permit reproduction and cannot prove that a submitted system
  avoided task-specific routing. Official verification requires further isolation
  and a separate review of the submitted system.

### Timing and fixtures

Use `load_catalog()` followed by `load_fixtures(catalog)` from
[bundle.py](../tools/dexjoco2_common/leaderboard/bundle.py). The compressed JSON
contains the prelude requests, robot transforms, recorded camera calibration
and controller metadata from the first episode in lexicographic UUID order per task.
It includes the cabinet visibility reference. Apply the prelude to the newly
sampled scene. It contains no demonstration layout or scored action sequence.
See the [data attribution](../tools/dexjoco2_common/leaderboard/resources/ATTRIBUTION.md).

For each successful demonstration, subtract the first observation's simulation
time from `success_sim_time`, then recover the integer tick count at 120 Hz.
This excludes preparation and the recording tail while retaining required holds.
For each task, take the larger of 1.5 times the mean duration and the longest
duration, then round up once to whole seconds. The first policy observation is
tick zero. Check the native success and failure conditions through the last
allowed physics tick before declaring a timeout. The full budget is 76,800
simulation seconds per board.

The recorded and current scene file hashes differ for `cabinet_retrieval`,
`childproof_bottle`, `fold_glasses`, `hammer_nail`, `photograph`, `pick_bucket`,
`pipette_transfer` and `power_screwdriving`. The leaderboard uses current scenes. Recorded hashes
document the timing reference. Hash comparison alone cannot establish behavioral
equivalence. Recheck these tasks when connecting the simulator.

To audit against the extracted Raw release and a checkout with all LFS assets,
use the simulation environment. The audit reads all 1,800 demonstration clocks
and checks the fixture contents. The optional rebuild writes a new directory.

```bash
export PYTHONPATH=src:tools
python -m dexjoco2_common.leaderboard check --raw datasets/DexJoCo2-Raw-extracted --root .
python -m dexjoco2_common.leaderboard.freeze --raw datasets/DexJoCo2-Raw-extracted --output outputs/leaderboard-audit
```

## Policy messages

[protocol.py](../tools/dexjoco2_common/leaderboard/protocol.py) defines JSON
headers and ordered raw observation buffers. The message format is independent of
LeRobot and the underlying transport. Use `example` for complete field names.

| Message | Contract |
|---|---|
| `reset` | Start a fresh opaque session, clear cached state and seed the policy. Keep the instruction, ordered active sides, enabled cameras and tactile rates fixed for the episode. |
| `observation` | Identify the session, control step, physics tick, tactile sample ticks and ordered tensor descriptors. Each descriptor names one contiguous C-order buffer. |
| `action` | Return the originating observation step, first target step, revision and one or more consecutive action vectors. Later revisions can replace unexecuted targets. Discard stale sessions. |
| `end` | Close the session and clear policy state. The evaluator retains outcomes, identities and privileged traces. |

Active sides are right only or right then left. The inactive left side holds its
target. Each side has 22 hand joints in the catalog order in radians, absolute
wrist xyz in metres and the first two rotation matrix columns concatenated.
Use the [dual-base midpoint frame](../tools/training/common/transforms.py)
with forward, left and up axes. State is shaped `[sides, 31]`. Each action
flattens that layout to 31 or 62 finite numbers. Images are RGB uint8 HWC at
640×480. Only enabled views are present. Cabinet retrieval receives ego only.

Observations, RGB, proprioception and action boundaries run at 30 Hz.
An enabled tactile stream defaults to 30 Hz. Omit disabled streams.
Finger wrench allows 30, 60 or 120 Hz. Deformation allows 30 Hz until higher
rates pass performance tests. Each observation includes 1, 2 or 4 samples
from the previous boundary exclusive through the current boundary inclusive.
At reset a null tick means zero padding. Keep the per-finger freshness mask
separate from sample validity. Never interpolate additional measurements.

| Stream | Layout and units |
|---|---|
| Proprioception | Little-endian float32 with the same side and joint order as actions |
| Finger wrench | Little-endian float32 `[history, sides, 5, 6]` in elastomer local axes about its origin, force in N then torque in N·m |
| Deformation | Little-endian float32 `[history, sides, 5, 240, 240]` in mm |
| Per-stream freshness | uint8 `[history, sides, 5]`, one for a fresh contact sample and zero otherwise |

Sync pauses simulation during inference. The experimental Async calculation
uses the evaluator's measured response latency, including communication and
policy processing. `earliest_step(k, latency_ns, queued_ns=0)` adds at least one
step and rounds total latency up to a 30 Hz boundary. Count queue time only once.
An 80 ms response is eligible at step `k + 3` even when the simulator runs slowly.
The live queue, resource accounting and fairness checks remain under development.

## Score an evaluator export

```bash
python -m tools.dexjoco2_common.leaderboard score --run run.json results-0.jsonl results-1.jsonl
```

The protocol identifier is `dexjoco2-leaderboard`. Use the `run` object from
`example` as the declaration format. Set a single
immutable system identifier, an Agent tag, all external data sources (an empty
list for none), delivered and used tactile rates, suite and mode.
`single_frozen` permits composition of general skills across all tasks.
`task_specific` is display-only. Private scores are always separate.
Only `evaluation=full` can be scored.

Write one final result per case. Compute `case_sha256` from the complete
manifest row and `run_sha256` from the complete run object using
`bundle.digest` (sorted compact JSON, ASCII escapes, UTF-8, no non-finite values).
Keep intermediate attempts in a separate log. `attempt` starts at one.
`elapsed_ticks` ends at the first successful tick for success and at the exact
limit for timeout. Only a success has a non-null `first_success_tick`.
`inference_ns` sums the durations of `inference_count` measured responses.

The [scorer](../tools/dexjoco2_common/leaderboard/scoring.py) counts `success`
as one and `failure` or `timeout` as zero. An unresolved `simulator_fault`,
`policy_error`, `invalid_config` or `debug_truncation` blocks scoring.
Only recoverable simulation faults may retry the original case.
Missing, duplicate, extra or mismatched records fail validation.

Rates are fractions in [0, 1]. Each seed gives equal weight to both conditions
and all tasks. Rank each board by the unrounded mean of its three seed scores.
Report the sample standard deviation with denominator two. The output includes
per-condition, per-task and arm breakdowns, mean time to success and mean
response latency. `eligible` indicates that the submitted metadata and complete
results meet the offline ranking rules. Official verification still requires a rerun.

## Development probes

Use the LeRobot environment for the legacy IPC diagnostic. The profile additionally
needs the simulator, a GPU and the legacy USB and assembly evaluation datasets.

```bash
export PYTHONPATH=tools
python -m tools.repo.leaderboard_probe partial-frame
ISAAC_PYTHON="$(conda run -n dexjoco2 python -c 'import sys; print(sys.executable)')"
python -m tools.repo.leaderboard_probe profile --dataset datasets/lerobot --sim-python "$ISAAC_PYTHON"
```

The baseline receiver waits past its deadline after reading a partial frame.
The profile runs four single-worker configurations with 30 warmup steps and
120 measured hold steps each. It compares receipt-based application with a
simulated 80 ms policy delay. It never enters the scorer.
