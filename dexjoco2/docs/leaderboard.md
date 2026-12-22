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

Both runs should end with `debug_truncation` after 12 steps.

## 3. Check your policy

Follow the [Policy SDK guide](policy-sdk.md) to connect your model or agent.
Set `POLICY` to the directory containing your `policy.py`. For a compatible
RGB and state model, you can [load a LeRobot checkpoint directly](../examples/leaderboard/README.md#lerobot-checkpoint).

Set `MODE` to one of the two execution modes. Each has its own ranking.

| Mode | How the simulator handles response time |
| --- | --- |
| Synchronous (`sync`) | Simulation pauses while your policy computes an action. |
| Real-Time Async (`real_time_async`) | The robot's actions are delayed by your policy's response time. |

```bash
POLICY=/path/to/my_policy
MODE=sync

dexjoco2-leaderboard check-policy \
  --policy-dir "$POLICY" --mode "$MODE" --policy-device cuda:0
```

The check verifies that your policy can control one or both arms without
starting the simulator.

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
Set `MODEL` to your system name and `SIZE` to `quick`, `core` or `full`.
Keep the policy options from step 3.

```bash
MODEL="Your model name"
SIZE=core
RUN="outputs/leaderboard/$MODEL-$MODE-$SIZE"

dexjoco2-leaderboard evaluate "--$SIZE" --mode "$MODE" --agent "$MODEL" \
  --policy-dir "$POLICY" --sim-devices cuda:0 --policy-device cuda:0 \
  --output "$RUN"
```

- Declare each additional training dataset with `--external-data "Dataset name"`.
- Use a new output directory for each run. To resume an interrupted run, repeat the same command.
- To extend a completed run, select a larger size and add `--extend-from` with the previous run directory. Keep the same policy, mode, settings and environment.

## 5. Review and export

Your overall score and per-task results are in `$RUN/report.json`.
Quick results stay local.

For Core or Full, enter your team name, model version, method type and access
level to create and validate your submission.

```bash
dexjoco2-leaderboard export --run "$RUN" --output "$RUN.zip" \
  --method "$MODEL" --team "Your team name" --model-version "Your model version" \
  --method-type policy --access closed

dexjoco2-leaderboard validate "$RUN.zip"
```

- Keep your team and model names consistent across versions. Choose `policy`, `agent` or `hybrid`.
- Both `open` and `closed` systems can rank. For `open`, share instructions via `--code URL` and any required weights via `--checkpoint URL`.
- For tactile comparisons, use the same board, evaluation size and `--comparison-id`. Describe training differences with `--comparison-notes`.

Share only the validated ZIP. Your own results are **Community** submissions.
**Official** means the organizers ran the evaluation independently. Both rank together.

## Ranking rules

Each leaderboard shows one result per model in each view.

| View | Which result counts? |
| --- | --- |
| Overall | Best result across all inputs |
| Vision | Best result with no tactile data received |
| Visuotactile | Best result using finger wrench, deformation maps or both |

Core and Full share a ranking. For the same version and input settings, Full
replaces Core. Across versions and settings, the highest score wins. Full
also reports the standard deviation across seeds.

Tasks, conditions and seeds carry equal weight. Failures and timeouts
count as zero. Each task allows the longer of 1.5 times the average human completion
time and the longest demonstration, rounded up to whole seconds. Timing stops at success.

**Use one fixed system for all tasks.** Agents can plan and combine
reusable skills. Do not update weights, use hidden simulator information or switch
to a dedicated policy for each task. Task-specific runs must use
`--policy-scope task_specific` and are unranked.
