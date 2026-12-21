# DexJoCo2 Leaderboard

Start with a two-episode trial. A ranked run requires **2,700 episodes on one
board**. Choose the board that matches what you want to measure.

| Board | What happens during inference |
| --- | --- |
| `sync` (default) | Simulation pauses while your policy computes its next action. |
| `real_time_async` | Measured response time delays actions on the 30 Hz control clock, even when simulation runs slower than real time. |

The boards rank independently. You can enter either one or run both separately.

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

Look for `"resources_verified": true`. If the command is missing after an
update, run `python -m pip install -e . --no-deps` in the activated environment.

### Choose how to run your policy

- **Default.** The evaluator runs the policy in a Bubblewrap (`bwrap`) sandbox.
  This requires user namespaces. If needed, an Ubuntu administrator can run
  `sudo apt install bubblewrap`.
- **Without sudo or user namespaces.** For your own trusted policy, add
  `--trusted-local` to `check-policy` and `evaluate`, including `evaluate --full`.
  The policy still runs in a separate process but has your account's file and
  network access. Only use this option for code you trust.

Private reruns require Bubblewrap. If the sandbox cannot start, the evaluator
stops unless you explicitly chose `--trusted-local` for a public run.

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

Use the same policy and sensor options for the check and the full run.

- **Separate Python environment.** Add `--policy-python /path/to/env/bin/python` if your model dependencies are installed there.
- **Tactile inputs.** Omit both flags for RGB and state alone. To enable touch, add either or both of `--finger-wrench 120` and `--deform-map 60`. Each accepts 30, 60 or 120 Hz. Maps default to uint8 TacMap.
- **Separate GPUs.** Use `--policy-device cuda:1` to leave GPU 0 for simulation.

## 4. Run the full evaluation

Use the policy and mode you checked in step 3. Replace `MyAgent` with your
agent tag. This example uses RGB and state.

```bash
RUN="outputs/leaderboard/my-policy-$MODE"

dexjoco2-leaderboard evaluate --full --mode "$MODE" --agent MyAgent \
  --policy-dir "$POLICY" --sim-devices cuda:0 --policy-device cuda:0 \
  --output "$RUN"
```

- If you checked your policy with `--trusted-local`, add it to the command above as well.
- For each enabled tactile stream, declare the frequency your policy actually uses. For example, add `--finger-wrench 120 --used-finger-wrench 120 --deform-map 60 --used-deform-map 60` if you use every sample. Use `0` for an unused stream.
- Declare each additional training data source with `--external-data "Dataset name"`.
- **To resume after interruption**, repeat the same command. Keep the policy, settings and environment unchanged. Use a new output directory for a different run.

## 5. Review and export your result

Check `report.json` in the run directory. Once all 2,700 episodes are complete,
replace the method and team names below and choose a new ZIP filename.

```bash
dexjoco2-leaderboard export --run "$RUN" \
  --method "My method" --team "My team" --output "$RUN.zip"

dexjoco2-leaderboard validate "$RUN.zip"
```

Share only the validated ZIP. Keep the run directory and logs private.
The ZIP records the isolation mode (`bubblewrap` or `trusted-local`).
Both modes produce self-reported community results. Official verification
requires a separate sandboxed rerun.

## Ranking rules

- Use one frozen system across all 18 tasks. General skills may be combined. Policies selected separately for each task must use `--policy-scope task_specific` and are displayed without a rank.
- Each task has 25 paired trials per seed for three official seeds. Both conditions start from the same physical setup. Randomized changes the appearance and instruction wording.
- Success counts as one. Failure or timeout counts as zero. Each task's time limit covers the longest human demonstration and at least 1.5 times the mean human duration, rounded up to whole seconds. Recording time after success is excluded.
- Both conditions and all tasks have equal weight. Each board ranks by mean success rate across seeds and reports the sample standard deviation. Sensor frequencies are disclosed and share the same ranking.
