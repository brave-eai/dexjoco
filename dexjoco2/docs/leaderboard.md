# DexJoCo2 Leaderboard

Evaluate a robot policy or agent on [18 simulated tasks](../src/dexjoco2/tasks/README.md).
**Quick** gives you a local score. **Core** and **Full** let you submit a result.

[Check your policy](#3-check-your-policy) · [Run an evaluation](#4-run-an-evaluation) · [Export](#5-review-and-export) · [Ranking](#ranking-rules) · [Troubleshooting](#troubleshooting)

## 1. Prepare the environment

Evaluation requires Linux, an NVIDIA RTX GPU and [Isaac Sim with the scene assets](installation.md#simulation-environment).
Run these commands from the repository root in the same terminal.

```bash
cd dexjoco2
conda activate dexjoco2
dexjoco2-leaderboard check --root .
```

Look for `"resources_verified": true`. If the command is missing,
run `python -m pip install -e . --no-deps` and try again.

### Choose how to run your policy

By default, Bubblewrap isolates your policy. On Ubuntu, install it with
`sudo apt install bubblewrap`. It requires Linux user namespaces.

For trusted code, adding `--trusted-local` to both `check-policy` and `evaluate`
lets the policy run with your account’s file and network access.

## 2. Try a short evaluation

This optional [example](../examples/leaderboard/torch_policy/) holds the robot
still. Expect two debug stops and no score.

```bash
dexjoco2-leaderboard evaluate \
  --policy-dir examples/leaderboard/torch_policy \
  --sim-devices cuda:0 --policy-device cuda:0 \
  --task insert_usb --debug-steps 12 \
  --output outputs/leaderboard/trial
```

## 3. Check your policy

Set `POLICY` to the directory containing your [`policy.py`](policy-sdk.md).
For a [LeRobot checkpoint](../examples/leaderboard/README.md#lerobot-checkpoint),
replace `--policy-dir` with `--checkpoint` and `--policy-python`.

| `MODE` | When to use it |
| --- | --- |
| `sync` | For [agents that need time to plan](#long-running-agents-and-timeouts). The simulator waits for each response. |
| `real_time_async` | For [testing with inference delay](policy-sdk.md#action-timing). The task clock keeps running. |

```bash
POLICY=/path/to/my_policy
MODE=sync

dexjoco2-leaderboard check-policy \
  --policy-dir "$POLICY" --mode "$MODE" --policy-device cuda:0
```

The check uses synthetic observations. Expect action dimensions **31 and 62**
for one and two arms. Use the same policy, [API](../examples/leaderboard/README.md#api-agents)
and [touch options](#if-your-policy-uses-touch) in the evaluation.

## 4. Run an evaluation

Each pair includes a **Standard** episode and a **Randomized** episode.
They share the physical setup but differ in appearance and instruction wording.

| `SIZE` | Pairs per task | Episodes | Result |
| --- | ---: | ---: | --- |
| `quick` | 10 | 360 | Local score |
| `core` | 25 | 900 | Ranked |
| `full` | 25 × 3 seeds | 2,700 | Ranked with standard deviation across seeds |

### Start the run

The example below runs Core with the policy from step 3. Set `SIZE=quick`
for a shorter run. Choose the [method](#choose-a-method) that matches your model.

```bash
MODEL="Your model name"
VERSION="Your model version"
METHOD=il
SIZE=core
RUN="outputs/leaderboard/$MODEL-$VERSION-$MODE-$SIZE"

dexjoco2-leaderboard evaluate "--$SIZE" --mode "$MODE" \
  --model-name "$MODEL" --model-version "$VERSION" --method-type "$METHOD" \
  --policy-dir "$POLICY" --sim-devices cuda:0 --policy-device cuda:0 \
  --output "$RUN"
```

- **Additional training data** — Add `--external-data "Dataset name"` for each source.
- **Parallel evaluation** — Use `--sim-devices cuda:0,cuda:1` for two GPUs or `cuda:0,cuda:0` for [two simulators on one GPU](#policy-lifetime).
- **Resume** — Repeat the same command with the original evaluator version and environment. Completed episodes carry over.
- **Extend** — Choose a larger size and a new output directory. Add `--extend-from /path/to/completed_run` and keep the other settings unchanged.

### Follow the run

The terminal shows progress, estimated time remaining and the running success
rate. For long predictions it also shows elapsed time and the latest heartbeat.
Use `--progress plain` for periodic summaries or `--progress off` to hide them.
`$RUN/progress.json` stays available in either mode.

## 5. Review and export

Open `$RUN/report.md` for the final score, task results and latency, or
`$RUN/report.json` for analysis. Extended runs score all episodes and
report runtime only for new work.

**Quick results stay local.** For Core or Full, export from the original
run directory and share the validated ZIP.

```bash
dexjoco2-leaderboard export --run "$RUN" --output "$RUN.zip" \
  --team "Your team name" --access closed

dexjoco2-leaderboard validate "$RUN.zip"
```

The ZIP includes results and trajectories for every episode, including failures.
Images, raw tactile data, private logs and weights stay local.

- **Open systems** — Use `--access open --code URL` and link any required weights with `--checkpoint URL`. Both open and closed systems can rank.
- **Tactile comparisons** — Use the same board, size and `--comparison-id`. Describe training differences with `--comparison-notes`.

## Ranking rules

**Success rate determines rank.** Sync and Real-Time Async have separate
rankings. Community submissions and Official runs by the organizers rank together.

| View | Eligible inputs |
| --- | --- |
| Overall | Any |
| Vision | No tactile input received |
| Visuotactile | Finger wrench, deformation maps or both in use |

- **Score** — Tasks, conditions and seeds carry equal weight. Reaching the
  task limit without success counts as failure. [Unresolved episodes](#troubleshooting)
  prevent scoring.
- **Model versions** — Each view shows one result per model. Full replaces
  Core for the same version and inputs. Otherwise the best score wins.
  Consistent team and model names group versions together.
- **Eligibility** — Ranked runs use one fixed system and only the observations
  provided to the policy. Agents can plan and combine skills. Task-specific
  policies use `--policy-scope task_specific` and are unranked.

## Evaluation options

### Choose a method

`METHOD` describes how your system generates actions. All methods compete together within each mode.

| System | `METHOD` |
| --- | --- |
| Imitation learning | `il` |
| Vision-language-action model, world action model or both | `vla`, `wam`, `vla_wam` |
| A vision-language model plans and a policy generates all actions | `vlm_il`, `vlm_vla`, `vlm_wam` |
| An agent generates actions directly | `agent` |
| An agent and a policy each generate some actions | `agent_il`, `agent_vla`, `agent_wam` |
| Other | `other` |

### If your policy uses touch

Vision uses the default inputs of RGB, robot state and the instruction.
For Visuotactile, enable at least one sensor and declare how often you use it.

| Input | `check-policy` and `evaluate` | Also add for a score |
| --- | --- | --- |
| Finger wrench | `--finger-wrench HZ` | `--used-finger-wrench USED` |
| Deformation maps | `--deform-map HZ` | `--used-deform-map USED` |

`HZ` is the rate you receive and `USED` is the rate you use. Choose 30, 60
or 120 Hz, with `USED` at most `HZ`. Use 0 for a sensor you receive but ignore.

### Long-running agents and timeouts

In Sync, predictions have **no total time limit by default**. The
[SDK sends heartbeats](policy-sdk.md#long-predictions) while your agent plans.
For a one-hour limit, add `--policy-timeout 3600`.

| Option for `check-policy` and `evaluate` | Default | What it limits |
| --- | ---: | --- |
| `--policy-startup-timeout` | 600 s | Model startup |
| `--policy-timeout` | 0 | Total time per prediction, even with heartbeats. Zero means unlimited. |
| `--policy-heartbeat-timeout` | 300 s | Silence during a prediction. Zero disables the check. |

`evaluate --sim-timeout` applies to simulator communication and defaults to 180 seconds.

### Policy lifetime

Each simulator loads its own copy of the model, so running two on one GPU
uses more memory. `--policy-device` accepts one shared device or one per
simulator. The model normally stays loaded across tasks and
[resets before each episode](policy-sdk.md#2-connect-your-inference-code).

## Troubleshooting

**Slow first launch.** Isaac Sim compiles shaders on first use. Later runs
reuse the cache. Set `XDG_CACHE_HOME` to move it to another local disk.

**Unresolved episode.** Check `termination_reason` in `$RUN/results.jsonl`.

| Reason | Where to look | Attempts |
| --- | --- | ---: |
| `simulator_fault` | Worker logs in `$RUN/workers/` | Up to 3 |
| `policy_error` | `$RUN/policy-*.log` and [timeouts](#long-running-agents-and-timeouts) | 1 |
| `invalid_config` | Error details in `$RUN/attempts/` | 1 |

**Blocked slot.** A previous process is still exiting. Other simulators
can finish their work. Once the reported PID exits, repeat the same
command to resume. Completed episodes carry over.
