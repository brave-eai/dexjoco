# DexJoCo2 Leaderboard

Use the offline tools to generate paired evaluation cases, inspect the policy
interface and recompute scores from completed runs. The [evaluator](#run-diagnostics)
executes Standard and Randomized cases in isolated processes. Choose
`--mode sync` (default) or `--mode real_time_async` for two independent boards
with the same scenes and task weights. Official verification remains in development. Existing training
commands continue to use their own evaluation loop.

## Run offline

From `dexjoco2/`, use Python 3.11 or 3.12. The commands below use only the
standard library. Both packages also expose `python -m dexjoco2_common.leaderboard`
after installation.

```bash
python -m tools.dexjoco2_common.leaderboard check
python -m tools.dexjoco2_common.leaderboard example
python -m tools.dexjoco2_common.leaderboard example --mode real_time_async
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

## Run diagnostics

Run from the `dexjoco2/` checkout in the [simulation environment](installation.md#simulation-environment)
with the pinned assets, Linux and Bubblewrap with user namespaces enabled. The
evaluator, each Isaac worker and each policy service run in separate processes.
The default policy copies the measured state into the next action. It needs
neither a training dataset nor a checkpoint.

```bash
export PYTHONPATH=src:tools
python -m tools.leaderboard --output outputs/leaderboard/hold-test \
  --task insert_usb --task cabinet_retrieval --finger-wrench 120 --deform-map --debug-steps 4
python -m tools.leaderboard --output outputs/leaderboard/tasks-test \
  --all-tasks --finger-wrench 120 --deform-map 120 --compress-deform --debug-steps 3
python -m tools.leaderboard --mode real_time_async --output outputs/leaderboard/async-test \
  --task insert_usb --task cabinet_retrieval --finger-wrench 120 --debug-steps 30
```

The default selects one pair each for USB and cabinet retrieval. The second
command tests all 18 tasks with one pair per task, 36 episodes in total.
Use `--condition standard` or `--condition randomized` to inspect one condition.
`--episodes-per-task N` selects the first N cases **per condition** per task
in manifest order (1–75). Omit `--debug-steps` to exercise actual task limits.
Use `--sim-devices cuda:0,cuda:1` to run independent episodes on two GPUs.
Each slot starts its own Isaac worker and binds tactile computation to the same
device. Repeat a device to share it between slots if memory permits. Each slot
also runs a separate policy process with a new session ID per attempt. The
sandbox does not expose GPU devices to policies. The built-in LeRobot adapter
uses the CPU. The simulation pauses during Sync inference.

Randomized episodes use a fresh Isaac scene for each visual seed. The worker
applies the object, environment and lighting edits before physics initialization,
then changes only the export cameras. This adds scene startup time. The evaluator
passes the per-episode instruction at policy reset. Before policy control, the
worker fingerprints the sampled reset recipe and task judgement parameters,
including the cabinet visibility region. The evaluator compares them with the
first completed reset for the pair. A mismatch blocks scoring.

### Select tactile inputs

Omit a sensor to disable it. Both `--finger-wrench` and `--deform-map` accept
30, 60 or 120 Hz independently. A flag without a rate selects 30 Hz.
The worker samples at physics ticks and bundles the samples into each
30 Hz observation. These sizes cover both hands before compression.

| Map rate | Samples per observation | TacMap bytes (default) | Raw depth bytes |
|---|---:|---:|---:|
| 30 Hz | 1 | 576,000 | 2,304,000 |
| 60 Hz | 2 | 1,152,000 | 4,608,000 |
| 120 Hz | 4 | 2,304,000 | 9,216,000 |

- **LeRobot Lite**. Use `--deform-map` to match the published 30 Hz uint8
  gray levels. Use `--deform-map 120` for four simulated samples in the same
  encoding. Both default to `--deform-format tacmap`. The worker applies
  the [dataset transform](../tools/dexjoco2_common/tacmap_image.py) once per
  finger and sample. It quantizes, clips and filters depth, so the original
  millimetres cannot be recovered from gray levels. For the published Deform
  models, cast the bytes to float32 in the range 0–255. The model divides by
  255 internally. Avoid repeating either the transform or normalization.
- **Raw**. Use `--deform-map 120 --deform-format mm` for 120 Hz simulated
  float32 millimetre depths. A policy previously reading float32 maps must
  select `mm` explicitly. The short forms `--deform-map mm` and
  `--deform-map tacmap` select their respective formats at 30 Hz.

Maps are uncompressed by default. Add `--compress-deform` for lossless LZ4.
The worker compresses each map window once and the evaluator forwards the
same block. The Python service restores the selected representation byte for
byte before calling `act`. This option requires `numcodecs` in the policy interpreter.
Each block has a four-byte little-endian uncompressed length inside the usual
transport frame. With maps enabled, the handshake, reset and run declaration
always include `deform_format`. Its `encoding` is `tacmap_uint8_v1` or `mm`,
and its `compression` is `none` or `lz4`. The tensor descriptor includes the
decoded shape, dtype and unit. The service works with the standard library
alone for uncompressed buffers. Both encodings use the same ranking.

### Use a policy

The default launcher creates an isolated filesystem, PID and network namespace.
It mounts system libraries, a trusted Python prefix, policy interface code and
the selected script or checkpoint read-only. Use a standalone Conda prefix or
system Python. Keep credentials and evaluation outputs out of these paths.
The launcher fails closed if isolation is unavailable. `--trusted-local`
explicitly disables this protection for trusted development code. Neither mode
currently implements submission resource quotas or official certification.

For a self-contained Python policy, pass `--policy-script /path/to/policy.py`.
The standard-library [service](../tools/dexjoco2_common/leaderboard/service.py)
handles the wire format. For example, a two-step hold policy can use

```python
from dexjoco2_common.leaderboard.service import Hold, serve

class TwoSteps(Hold):
    def act(self, header, buffers):
        return super().act(header, buffers) * 2

serve(TwoSteps)
```

Implement `reset(message)` to clear episode state and seed additional libraries
with `message["policy_seed"]`. The service seeds Python's random module.
`act(header, buffers)` receives named bytes and returns a list of flat actions
or a complete action message. The evaluator requests another chunk when the
current one runs out. Set `feedback = True` to request feedback at every
available boundary and send higher revisions for queued, unexecuted targets.
In Async the evaluator skips intermediate observations while a request is
in flight, as described under [action scheduling](#action-scheduling). A Sync response must leave
an executable action for the current step. Optional `configure(hello)` and
`end()` hooks run at negotiation and episode end.

For a local [LeRobot checkpoint](../tools/leaderboard/lerobot.py), activate the
simulation environment and pass the other interpreter explicitly.

```bash
POLICY_PYTHON="$(conda run -n lerobot python -c 'import sys; print(sys.executable)')"
python -m tools.leaderboard --output outputs/leaderboard/model-test \
  --policy-python "$POLICY_PYTHON" --checkpoint /path/to/pretrained_model --debug-steps 4
```

The built-in checkpoint adapter supports RGB and state only. Supply a custom
`--policy-script` for tactile models. The adapter loads local weights and
saved processors on CPU. Use hand-first
midpoint-frame RGB and proprioception checkpoints with 640×480 inputs. A 31D
model can control only the right arm. A 62D model supports both task types.
Inactive state slots and unavailable camera views are zeroed. Only active
actions reach the simulator. The adapter cannot infer wrist coordinates from
tensor shapes. Ensure the checkpoint uses the conventions below.

### Run or partition either public board

Only `--full` selects the complete public manifest for scoring. Supply an Agent
tag, keep the same policy and settings across shards, and repeat `--external-data`
for each additional training source. Omitting that flag declares no additional
sources. The default scope is `single_frozen`. Use `--policy-scope task_specific`
for an unranked entry. For a custom policy, declare actual consumption of each
enabled stream with `--used-finger-wrench` and `--used-deform-map` (0 for unused).

Use the same `--mode` on every shard. Keep the two modes in separate output
directories. Run each shard once with its own directory. For example, on two hosts use
`SHARD=0` on one and `SHARD=1` on the other.

```bash
export PYTHONPATH=src:tools
SHARD=0
python -m tools.leaderboard --full --agent example --policy-script /path/to/policy.py \
  --finger-wrench 120 --used-finger-wrench 120 --deform-map 60 --used-deform-map 60 \
  --compress-deform --shard "$SHARD" --shards 2 --output "outputs/leaderboard/part-$SHARD"
```

Omit the shard options for a single run. Full runs require isolation and
disallow task filters, one-sided condition selection and debug limits. Once
the files are available together, recompute the combined score with

```bash
python -m dexjoco2_common.leaderboard score --run outputs/leaderboard/part-0/run.json \
  outputs/leaderboard/part-0/results.jsonl outputs/leaderboard/part-1/results.jsonl
```

### Inspect or resume a run

Use a new directory or a private directory with mode `0700`. Repeating the same
command reuses completed episodes and recovers journaled attempts. A different
case set, model identity, debug limit or sensor selection requires a new run.
An exclusive lock prevents simultaneous writers. Slot count may change.

| Path under the output directory | Contents |
|---|---|
| `run.json`, `plan.json` | Run declaration, case fingerprints and debug cap |
| `workers/`, `policy-*.log` | Private worker logs, seed traces, failure diagnostics and policy stderr |
| `pairs/` | Pinned reset, physics and judgement fingerprints shared by each pair |
| `attempts/` | Attempt outcomes, visual settings, errors and private Async timelines for completed episodes |
| `episodes/`, `results.jsonl` | Atomically published final records and a deterministic export |
| `report.json` | Counts by task, condition and seed, retries, timing totals and an optional full score |

Only recoverable simulator faults can trigger automatic retries, with at most
three attempts per case. Each retry replaces both processes and reuses both
seeds. Policy errors and invalid configurations are terminal. The command exits
nonzero on unresolved errors. A debug cap yields `debug_truncation` if the
task has not already ended. Diagnostic runs, partial shards and unresolved
evaluations have a null score. Resume checks the final record against its
attempt journal and the pair settings. Treat the directory as evaluator-private.

## Frozen inputs

The [rules](../tools/dexjoco2_common/leaderboard/resources/rules.json),
[catalog](../tools/dexjoco2_common/leaderboard/resources/catalog.json) and
[alternate instructions](../tools/dexjoco2_common/leaderboard/resources/instructions.json)
determine the [suite fingerprint](../tools/dexjoco2_common/leaderboard/resources/suite.sha256).
It covers the per-task fixture digests, current scene hashes, native task and
sensor implementation, the TacMap transform, asset inventory, camera constraints and generator identifier.
The simulator uses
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
  background, lighting and export camera randomization. The worker passes the
  visual seed and fixture ID to the [replay randomizers](../src/dexjoco2/replay/randomization.py).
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
equivalence. Use action replay to check a demonstration before reusing its sensor data.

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
The policy subprocess uses stdin and stdout with a four-byte big-endian length
before each JSON header and each binary buffer. The evaluator sends `hello`
with the action convention and tactile rates. The service echoes the fields
with type `ready` and a boolean `feedback` flag. Each reset requires a session
acknowledgment. End messages are echoed. Reserve stdout for protocol frames.

| Message | Contract |
|---|---|
| `reset` | Start a fresh opaque session, clear cached state and seed the policy. Keep the instruction, ordered active sides, enabled cameras and tactile rates fixed for the episode. |
| `observation` | Identify the session, control step, physics tick, tactile sample ticks and ordered tensor descriptors. Each descriptor names a contiguous C-order tensor after decoding. |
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
Finger wrench and deformation each allow 30, 60 or 120 Hz.
Each 30 Hz window includes 1, 2 or 4 samples per enabled stream
from the previous boundary exclusive through the current boundary inclusive.
At reset a null tick means zero padding. The per-stream `sample_valid` values
mark those slots false. Keep the per-finger freshness mask
separate from sample validity. Never interpolate additional measurements.

| Stream | Layout and units |
|---|---|
| Proprioception | Little-endian float32 with the same side and joint order as actions |
| Finger wrench | Little-endian float32 `[history, sides, 5, 6]` in elastomer local axes about its origin, force in N then torque in N·m |
| Deformation | `[history, sides, 5, 240, 240]`, uint8 TacMap gray levels by default or little-endian float32 mm |
| Per-stream freshness | uint8 `[history, sides, 5]`, one for a fresh contact sample and zero otherwise |

## Real-Time Async

The simulator and policy can run concurrently. The evaluator models 30 Hz
control using measured policy response times even when rendering is slower
than real time. Each slot has one inference channel. At boundary `k`, the
evaluator measures elapsed monotonic nanoseconds from dispatch through transfer,
policy work, return and validation of each response. Worker rendering, scene
startup, reset and observation construction precede dispatch. There is no
extra virtual queue delay because only the latest observation is dispatched.

For latency `L` in nanoseconds the earliest eligible step is
`k + max(1, ceil(30 * L / 1_000_000_000))`. An 80 ms response first applies
at `k + 3`. A slow simulator may receive it during the first two steps and
still waits for step three. A fast simulator waits at each boundary until the
result is known or the measured time rules out application at that boundary.
The channel stays occupied through the final response's virtual release time.

### Action scheduling

- Returning a list of actions sets `target_step` to null in Async. The first
  element starts on the first eligible step. Sync lists start at `k`.
- An explicit integer target is absolute and at least `k`. Expired elements
  are dropped in place. For a four-action block starting at `k` with 80 ms
  latency only the fourth element is usable. A higher `revision` wins for an
  unexecuted target. Ties keep the first accepted action.
- The controller holds its reset targets until the first executable action,
  then holds the last commanded target across gaps. These steps consume the
  normal task budget. The final response is drained for accounting only.
- A policy with `feedback = True` receives a fresh observation whenever the
  channel is free. Otherwise, requests resume when the next step has no
  buffered target. An Async `act` generator may yield successive action
  lists or action dictionaries. Each yield is timed independently. The service
  emits `action_part` messages followed by a `complete` envelope with protocol,
  session and observation step. A normal return emits one `action` instead.
  The whole response shares a single timeout, at most 64 segments and 4 MiB
  total JSON payload with at most 1 MiB per message.

### Observations while busy

Only the newest RGB and state are retained for the next request. Enabled
tactile streams carry up to eight consecutive 30 Hz windows since the previous
request, including the current window. Older windows are counted in
`dropped_windows`. The header gives `tactile_windows`, actual `sample_ticks`
and validity. A descriptor with `wire_blocks=N` uses N length-prefixed blocks
in chronological order, one per window, before the next descriptor. The Python
service decompresses each map block independently and concatenates the bytes.
Read the tensor's full history dimension from the header. For example, an
80 ms response with 120 Hz wrench normally yields 12 wrench samples at the next call.

### Verification and timing

Each Async attempt launches a fresh policy process, with no evaluator-supplied
warmup. The evaluator suspends its process group between requests, including
the gap after handshake. Bubblewrap isolates the policy by default. These
controls cover the local CPU policy path. They do not certify hardware
equivalence, enforce resource quotas or isolate work delegated to external
accelerators. Use the same hardware and slot count for comparisons.

Completed attempts store a private `timeline`. Its request records contain
the source step, relative dispatch, validated receipt and completion timestamps
in nanoseconds, release steps and per-part discard reasons. Each entry of
`steps` is either null for hold or `[request_index, part_index, action_offset]`.
Resume replays the timeline and checks its digest and counts. To inspect one
public attempt without Isaac, run

```bash
python -m tools.dexjoco2_common.leaderboard verify-timing /path/to/attempts/CASE/1.json
```

The timing report pools final request latencies for P50, P95 and P99. Mean
action age uses execution step minus observation step for newly applied
targets only. Hold rate divides held steps by all control steps. Expiry rate
divides late elements by all proposed elements. Replacement and episode-end
discards are separate. RTF divides summed simulated time by summed per-episode
control-loop wall time, excluding initialization and final drain. A diagnostic
or incomplete run has no ranking score.

## Score an evaluator export

```bash
python -m tools.dexjoco2_common.leaderboard score --run run.json results-0.jsonl results-1.jsonl
```

The protocol identifier is `dexjoco2-leaderboard`. Use the `run` object from
`example` as the declaration format. Set a single
immutable system identifier, an Agent tag, all external data sources (an empty
list for none), delivered and used tactile rates, map encoding and compression
when enabled, suite and mode.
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

## Pilot a 120 Hz training recording

Use one extracted Raw Core episode with its original `contacts.zarr` and
`contacts.json`. The [pilot exporter](../tools/leaderboard/replay_wrench.py)
physically replays the recorded actions including the recording tail. It reads
the force sensor after each physics step and stores the initial and final
boundaries. Source files are read-only.

```bash
PYTHONPATH=src:tools python -m tools.leaderboard.replay_wrench \
  --core datasets/DexJoCo2-Raw-extracted/core/insert_usb/01507409-6f4b-403a-8f5e-7aad706b0cb9 \
  --output outputs/leaderboard/wrench-pilot
```

Inspect `report.json` for replay validation, success tick, clock drift,
per-component errors and freshness mismatches. Only a matching replay with
exact agreement at the stored 30 Hz boundaries produces `wrench.npz`.
Other completed replays produce `diagnostic.npz` and a nonzero exit code.
Use the integer `control_ticks` to align the original observations to
`physics_tick`, `contact_sim_time`, `finger_wrench` and `contact_report_fresh`.

## Development probes

The sensor probe measures simulation and worker IPC. Add `--with-policy` for
a sandboxed hold policy including observation transfer, decompression and
action return. Repeat with different rates, compression settings and slot
counts. The report includes mean observation buffer bytes on the wire, peak
worker RSS, step latency and aggregate throughput. A stationary hand can yield
mostly zero depth, so also check compression with representative contact data.

```bash
PYTHONPATH=src:tools python -m tools.repo.leaderboard_probe tactile \
  --task assembly --finger-wrench 120 --deform-map 120 --warmup 10 --steps 60 \
  --with-policy --compress-deform
```

Use the CPU clock probe to compare fast, paced 30 Hz and slow simulators
with a sandboxed fixed-delay policy. The report shows application boundaries,
wall-clock receipt boundaries and a replay check. Run the CPU regressions from the checkout with
Gymnasium and pytest installed. The isolation test needs Linux user namespaces
and Bubblewrap. The local ACT test runs when LeRobot is installed.

```bash
PYTHONPATH=src:tools python -m tools.repo.leaderboard_probe async-clock --delay-ms 80
DEXJOCO_TEST_BWRAP=1 python -m pytest -q tests/test_leaderboard_sync.py tests/test_leaderboard_async.py
```

Use the LeRobot environment for the legacy IPC diagnostic. The profile additionally
needs the simulator, a GPU and the legacy USB and assembly evaluation datasets.

```bash
export PYTHONPATH=tools
python -m tools.repo.leaderboard_probe partial-frame
ISAAC_PYTHON="$(conda run -n dexjoco2 python -c 'import sys; print(sys.executable)')"
python -m tools.repo.leaderboard_probe profile --dataset datasets/lerobot --sim-python "$ISAAC_PYTHON"
```

The partial-frame probe should report `deadline_enforced=true` after about
0.2 seconds, even though the second byte is scheduled after 1.1 seconds.
The profile runs four single-worker configurations with 30 warmup steps and
120 measured hold steps each. It compares receipt-based application with a
simulated 80 ms policy delay. It never enters the scorer.
