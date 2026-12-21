# DexJoCo2 Leaderboard

Choose one board and one evaluation size. **Core is enough to rank.**
Full is encouraged for a more reliable comparison.

| Board | What happens during inference |
| --- | --- |
| `sync` (default) | Simulation pauses while your policy computes its next action. |
| `real_time_async` | Measured response time delays actions on the 30 Hz control clock, even when simulation runs slower than real time. |

The boards rank independently. Each pair includes one Standard episode and one Randomized episode with the same physical setup. Randomized changes the appearance and instruction wording.

| Evaluation | Seeds | Pairs per task per seed | Episodes | Result |
| --- | ---: | ---: | ---: | --- |
| Quick | 1 | 10 | 360 | Local score only |
| Core | 1 | 25 | 900 | Ranked |
| Full | 3 | 25 | 2,700 | Ranked with seed standard deviation |

All three cover 18 tasks and all ten instruction variants per task. Quick and Core use seed 2741. Full adds 5189 and 9323.

Only results with the same evaluation suite fingerprint can be combined. Start a new run if the suite has changed.

## 1. Prepare the environment

Use Linux and an NVIDIA RTX GPU. Follow the
[installation guide](installation.md#simulation-environment) to set
up Isaac Sim and download the scene assets. Evaluation requires no training
datasets or human recordings.

From the repository root, run the following commands in one terminal.

```bash
cd dexjoco2
conda activate dexjoco2
dexjoco2-leaderboard check --root .
```

Look for `"resources_verified": true` and `"episodes_per_mode": 2700` for the
default Full check. If the command is missing or reports the old size after
an update, run `python -m pip install -e . --no-deps` in the activated environment.

### Choose how to run your policy

- **Default.** The evaluator runs the policy in a Bubblewrap (`bwrap`) sandbox.
  This requires user namespaces. If needed, an Ubuntu administrator can run
  `sudo apt install bubblewrap`.
- **Without sudo or user namespaces.** For your own trusted policy, add
  `--trusted-local` to `check-policy` and `evaluate`, including scored runs.
  The policy still runs in a separate process but has your account's file and
  network access. Only use this option for code you trust.

**API agents.** For public runs with a trusted agent, add `--api-model provider/model-revision` to both commands. This enables host network access inside Bubblewrap. Pin the remote model revision and include all API calls in the policy's measured response time. See [API credentials](../examples/leaderboard/README.md#api-agents). Private reruns require offline Bubblewrap isolation.

## 2. Try a short evaluation

This example runs on a single GPU using a built-in dummy policy that holds
the robot's current pose. Use it to verify the evaluation pipeline before
integrating your own policy.

```bash
dexjoco2-leaderboard evaluate \
  --policy-dir examples/leaderboard/torch_policy \
  --sim-devices cuda:0 --policy-device cuda:0 \
  --task insert_usb --debug-steps 12 \
  --output outputs/leaderboard/trial
```

Expect one Standard and one Randomized episode. Both normally end with
`debug_truncation` at 12 steps. Trial runs have no ranking score.

## 3. Check your policy

Set `POLICY` to your own [policy directory](../examples/leaderboard/README.md)
and choose `sync` or `real_time_async`. This checks your policy's inputs and
outputs for both single-arm and two-arm tasks without starting Isaac Sim.

```bash
POLICY=/path/to/my_policy
MODE=sync

dexjoco2-leaderboard check-policy \
  --policy-dir "$POLICY" --mode "$MODE" --policy-device cuda:0
```

Keep the same policy and sensor options for evaluation.

- **Separate Python environment.** Add `--policy-python /path/to/env/bin/python` if your model dependencies are installed there.
- **Tactile inputs.** Omit both flags for RGB and state alone. To enable touch, add either or both of `--finger-wrench 120` and `--deform-map 60`. Each accepts 30, 60 or 120 Hz. Maps default to uint8 TacMap.
- **Separate GPUs.** Use `--policy-device cuda:1` to leave GPU 0 for simulation.

## 4. Run an evaluation

Use `--quick` for a local score, `--core` for a ranking entry or `--full` for three seeds.
You can start at any size. The following example runs Core with RGB and state.

```bash
RUN="outputs/leaderboard/my-policy-$MODE-core"

dexjoco2-leaderboard evaluate --core --mode "$MODE" --agent MyAgent \
  --policy-dir "$POLICY" --sim-devices cuda:0 --policy-device cuda:0 \
  --output "$RUN"
```

- Replace `MyAgent` with a stable system tag. Repeat any `--trusted-local` or API options used during the check.
- Declare actual tactile use for each enabled input, e.g. `--finger-wrench 120 --used-finger-wrench 120 --deform-map 60 --used-deform-map 60`. Use `0` for an unused stream.
- Declare each additional training data source with `--external-data "Dataset name"`.
- **Resume** by repeating the same command. Use a new output directory for different settings.
- **Upgrade** by choosing a larger size, adding `--extend-from "$RUN"` and setting a new `--output`. A completed run can be reused when the system, board, settings and environment match. Quick to Core adds 540 episodes. Core to Full adds 1,800.

## 5. Review and export

The evaluator writes `report.json` automatically. Check that all episodes finished and `score` is present. Quick scores stay local. For Core or Full, choose a new ZIP name and fill in your details.

```bash
dexjoco2-leaderboard export --run "$RUN" --output "$RUN.zip" \
  --method "My model" --team "My team" --model-version "1.0" \
  --method-type policy --access closed

dexjoco2-leaderboard validate "$RUN.zip"
```

- Use a consistent model name across versions and input combinations. Select `policy`, `agent` or `hybrid`.
- Choose `open` when others can run your system independently. Provide `--code URL` with instructions and `--checkpoint URL` for any required weights. Otherwise choose `closed`. Both are eligible.
- For optional ablations, share a `--comparison-id` across comparable runs, specify `--comparison-type modality`, `frequency` or `other`, and disclose training differences with `--comparison-notes`.
- Share only the validated ZIP. Keep logs and run directories private. All local submissions are **Community** results. Only an independent organizer run can receive **Official** status. Both sources use the same ranking rules.

## Ranking rules

- Use one frozen system across all tasks. Agents, planners, reusable skills and mixtures of experts are allowed. Do not switch task-specific policies manually or by task ID or instruction matching, use privileged information or update weights during evaluation. Task-specific systems must declare `--policy-scope task_specific` and remain unranked.
- Each team and model has one Vision and one Visuotactile slot per board. Declared Wrench, Deform and Both inputs share the latter across frequencies. Overall includes both slots. Full takes precedence over Core in a slot, then higher mean wins. Preview with `dexjoco2-leaderboard rank first.zip second.zip --view overall`.
- Success counts as one. Failure or timeout counts as zero. The time limit is the greater of the longest human demonstration and 1.5 times the mean, rounded up to whole seconds. Recording time after success is excluded.
- Conditions and tasks have equal weight. Rank by mean success rate across seeds. Only Full reports the sample standard deviation across seeds.
