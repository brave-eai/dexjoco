# DexJoCo2 Leaderboard

The DexJoCo2 Leaderboard ranks robot policies and agents by their average
success rate across [18 manipulation tasks](../src/dexjoco2/tasks/README.md)
in simulation. You can participate with or without tactile input.

Run the evaluation on your own GPU. The evaluator saves a local report.
To enter the leaderboard, [export and submit your results](#5-review-and-export).

## 1. Prepare the environment

Evaluation requires Linux and an NVIDIA RTX GPU. Follow the [installation guide](installation.md#simulation-environment)
to set up Isaac Sim and download the scene assets.

Start in the repository root and use the same terminal throughout.

```bash
cd dexjoco2
conda activate dexjoco2
dexjoco2-leaderboard check --root .
```

Look for `"resources_verified": true`. If the command is missing, run
`python -m pip install -e . --no-deps` and try again.

### Choose how to run your policy

- **Default.** Bubblewrap (`bwrap`) isolates your policy and requires Linux user namespaces. Ubuntu administrators can install it with `sudo apt install bubblewrap`.
- **Without Bubblewrap.** Add `--trusted-local` to `check-policy` and `evaluate`. This gives the policy your account's file and network access. Use it only for trusted code.

## 2. Try a short evaluation

This optional check runs two short episodes with a built-in policy that
holds the robot still. The results do not count toward your score.

```bash
dexjoco2-leaderboard evaluate \
  --policy-dir examples/leaderboard/torch_policy \
  --sim-devices cuda:0 --policy-device cuda:0 \
  --task insert_usb --debug-steps 12 \
  --output outputs/leaderboard/trial
```

The report should show two debug stops and no score.

## 3. Check your policy

Follow the [Policy SDK guide](policy-sdk.md) to connect your model or agent.
Set `POLICY` to the directory containing your `policy.py`. For a compatible
RGB and state model, you can [load a LeRobot checkpoint directly](../examples/leaderboard/README.md#lerobot-checkpoint).

Set `MODE` to one of the two execution modes. Each has its own ranking.

| Mode | How the simulator handles response time |
| --- | --- |
| Synchronous (`sync`) | Simulation pauses while your policy computes an action. |
| Real-Time Async (`real_time_async`) | The simulator keeps stepping during inference. The evaluator requests a new plan when less than 80% of the action horizon remains and blends overlapping targets. |

All Async policies use the [same scheduling rules](policy-sdk.md#action-timing).
Return the full predicted sequence so the evaluator can align it to the
observation and discard steps that elapsed during inference. A single
untimed action applies at the first available control step.

```bash
POLICY=/path/to/my_policy
MODE=sync

dexjoco2-leaderboard check-policy \
  --policy-dir "$POLICY" --mode "$MODE" --policy-device cuda:0
```

The check verifies that your policy can control one or both arms without
starting the simulator.

### Long-running agents and timeouts

Use `--mode sync` when an agent needs minutes to plan. A 30-minute prediction
adds 30 minutes to measured inference time while the simulation clock stays
still. With Real-Time Async, the task clock advances during planning. If the
task reaches its time limit without success, the episode counts as a failure.

Both `check-policy` and `evaluate` accept these options in seconds.

| Option | Default | What it limits |
| --- | ---: | --- |
| `--policy-startup-timeout` | 600 | Model loading and the initial handshake |
| `--policy-timeout` | 0 | Total time per prediction, including observation transfer and all streamed replies. Zero allows unlimited time. |
| `--policy-heartbeat-timeout` | 300 | Silence during a prediction. Zero disables this check. |

The [SDK sends heartbeats automatically](policy-sdk.md#long-predictions).
An agent can keep sending heartbeats while stuck on an API call. To bound
each prediction to one hour, add `--policy-timeout 3600`. A heartbeat never
extends this limit. A policy timeout during an episode produces a
`policy_error` and leaves the episode unresolved.

Reset and end acknowledgements each have a separate 60-second deadline.
The simulator timeout (`evaluate --sim-timeout`, default 180 seconds)
applies to simulator communication and does not limit Sync planning.

### Policy lifetime

Sync and Real-Time Async both load the policy once per simulator slot.
Each episode starts with a [policy reset](policy-sdk.md#2-connect-your-inference-code)
and an empty action queue. The evaluator discards the process after a policy
or simulator error. Changing tasks or randomized scenes can still restart
the simulator while the policy stays loaded. If an Async prediction is still
running 100 ms after the episode ends, the evaluator stops that policy process
and loads a fresh one for the next episode. The task outcome stands.

If a simulator or policy process is still exiting two seconds after
`SIGKILL`, the evaluator logs its PID and collects it in the background.
Before starting another process in that slot, the evaluator waits up to
30 more seconds. If the process is still alive, the slot becomes `blocked`
and the other slots finish their work. The run exits with an error and
keeps completed episodes. Once the reported PID has exited, repeat the
same command with the same evaluator version and environment to resume.
Waiting for cleanup consumes no episode attempts.

### If your policy uses touch

By default, your policy receives camera images, robot state and the task
instruction. To enable touch, add the relevant options in steps 3 and 4.
Replace `HZ` with the requested frequency and `USED` with the frequency your
policy actually uses. Choose 30, 60 or 120 Hz for each input.

| Input | Add to `check-policy` | Add to `evaluate` in step 4 |
| --- | --- | --- |
| Finger wrench | `--finger-wrench HZ` | `--finger-wrench HZ --used-finger-wrench USED` |
| Deformation maps | `--deform-map HZ` | `--deform-map HZ --used-deform-map USED` |

For the Vision ranking, leave both inputs off. If you enable touch,
you must use at least one tactile input.

## 4. Run an evaluation

An episode is one attempt at a task. Each pair of episodes starts from the
same physical setup. **Standard** uses the original scene and instruction.
**Randomized** changes the appearance and instruction wording.

| Your goal | Evaluation | Pairs per task | Total episodes |
| --- | --- | ---: | ---: |
| Get a local score only | Quick (`--quick`) | 10 | 360 |
| Submit a ranked result | Core (`--core`) | 25 | 900 |
| Submit a ranked result across three random seeds | Full (`--full`) | 25 per seed | 2,700 |

For a ranked result, use [one fixed system across all tasks](#ranking-rules).
Set your model name, version and method before you start. Keep the same name
across versions. Choose `quick`, `core` or `full` for `SIZE`.

### Choose a method

Select `METHOD` by how the system generates robot actions. The labels follow
[RoboDojo's distinction between planning and action generation](https://github.com/RoboDojo-Benchmark/RoboDojo/issues/75).
All methods share the same ranking in each execution mode.

| How your system controls the robot | `METHOD` |
| --- | --- |
| Imitation learning policy | `il` |
| Vision-language-action model, world action model, or both | `vla`, `wam`, `vla_wam` |
| A vision-language model plans and a policy generates all actions | `vlm_il`, `vlm_vla`, `vlm_wam` |
| An agent generates actions directly | `agent` |
| An agent and a policy each generate some actions | `agent_il`, `agent_vla`, `agent_wam` |
| Other control methods | `other` |

### Start the run

Keep the policy and input options from step 3.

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

- Declare each additional training dataset with `--external-data "Dataset name"`.
- Use a new output directory for each run. To resume an interrupted run, repeat the same command.
- To extend a completed run, select a larger size and add `--extend-from` with the previous run directory. Keep the same policy, mode, settings and environment.

The first launch can take longer while Isaac Sim compiles shaders. Each
concurrent simulator gets a separate cache that later runs can reuse.
By default, caches live under `~/.cache/dexjoco2/leaderboard/`. Set
`XDG_CACHE_HOME` to a writable local directory to use a different disk.

### Follow the run

The terminal shows each worker’s current task, episode and control step.
For predictions lasting at least five seconds, it shows the time spent
predicting and the age of the latest heartbeat when available.
The remaining time estimate updates as episodes finish. The running success
rate covers completed successes and failures. Use the final report for your score.

When you redirect output to a log, the evaluator prints a summary every
30 seconds. Use `--progress plain` for the same format in a terminal or
`--progress off` to hide progress. In all modes, `$RUN/progress.json` updates
about once a second.

## 5. Review and export

Open `$RUN/report.md` for your overall success rate, task results and inference
latency. The evaluator also saves `$RUN/report.json` for analysis. When you
extend a run, the score covers all episodes. Wall time and throughput cover
only work in the new run directory.

Quick results stay local. For Core or Full, export the results with your team
name and access level. Keep the run directory intact until you finish exporting.

The ZIP includes the results and a losslessly compressed trajectory for every
episode, including failures. It records the initial scene, actions at 30 Hz,
and robot and object states at 2 Hz. It also captures the first and last states
and changes in key task signals. These records let the organizers review a run.
Camera images, raw tactile data, private logs and model weights stay out of the ZIP.

```bash
dexjoco2-leaderboard export --run "$RUN" --output "$RUN.zip" \
  --team "Your team name" --access closed

dexjoco2-leaderboard validate "$RUN.zip"
```

- Keep your team name consistent across versions.
- Both `open` and `closed` systems can rank. For `open`, share instructions via `--code URL` and any required weights via `--checkpoint URL`.
- For tactile comparisons, use the same board, evaluation size and `--comparison-id`. Describe training differences with `--comparison-notes`.

Share only the validated ZIP. Your own results are **Community** submissions.
**Official** means the organizers ran the evaluation independently. Both rank together.

## Ranking rules

Each leaderboard shows one result per model in each view.
The `rank` command includes inference time and latency percentiles under
`performance`. Ranking uses the success rate alone.

| View | Which result counts? |
| --- | --- |
| Overall | Best result across all inputs |
| Vision | Best result with no tactile data received |
| Visuotactile | Best result using finger wrench, deformation maps or both |

Core and Full share a ranking. For the same version and input settings, Full
replaces Core. Across versions and settings, the highest score wins. Full
also reports the standard deviation across seeds.

Tasks, conditions and seeds carry equal weight. Each episode counts as a
success or a failure. Reaching the task limit without success counts as a
failure. A run with unresolved simulator or policy errors receives no score.

Each task allows the longer of 1.5 times the average human completion time
and the longest demonstration, rounded up to whole seconds. Timing stops at success.

**Use one fixed system for all tasks.** Agents can plan and combine
reusable skills. Do not update weights, use hidden simulator information or switch
to a dedicated policy for each task. Task-specific runs must use
`--policy-scope task_specific` and are unranked.
