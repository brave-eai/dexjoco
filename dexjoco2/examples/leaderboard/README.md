# Connect your policy to the DexJoCo2 Leaderboard

Use the [Policy SDK guide](../../docs/policy-sdk.md) for the `policy.py`
template, observation fields and action format.

After [setting up the environment](../../docs/leaderboard.md#1-prepare-the-environment),
run the check for your policy format from `dexjoco2/`. If your policy needs a
different Python environment, add `--policy-python /path/to/env/bin/python`.

If Bubblewrap is unavailable, see [how to run your own trusted policy](../../docs/leaderboard.md#choose-how-to-run-your-policy).

## Policy directory

Put `policy.py`, local modules, configuration and weights in one directory.
Avoid symlinks and keep logs, secrets and evaluation outputs elsewhere.
See the [PyTorch policy directory](torch_policy/) for the expected layout.

```bash
dexjoco2-leaderboard check-policy \
  --policy-dir /path/to/my_policy --policy-device cuda:0
```

## Single Python file

Use `--policy-script` in place of `--policy-dir` for a self-contained policy.

```bash
dexjoco2-leaderboard check-policy --policy-script /path/to/policy.py
```

| Bundled policy | Options to add for the check |
| --- | --- |
| [Hold the current pose](hold_policy.py) | No extra options |
| [RGB and state](rgb_policy.py) | No extra options |
| [Finger wrench and deformation maps](tactile_policy.py) | `--finger-wrench 120 --deform-map 60` |
| [Return a full plan for automatic replanning and blending](action_chunk_policy.py) | `--mode real_time_async` |
| [Revise targets within a streamed response](async_policy.py) | `--mode real_time_async` |

## API agents

Store your API key in the `MODEL_API_KEY` environment variable. Add these
options to both `check-policy` and `evaluate`.

```bash
--api-model provider/model-revision --api-key-env MODEL_API_KEY
```

Use the same model version throughout. Your policy can read `DEXJOCO_API_MODEL`
and `DEXJOCO_API_KEY`. The model name is public. Keep keys out of names, files and logs.
These options allow network access, including local services. Make API calls during
prediction so Async includes the time spent waiting for responses.
For [long planning calls](../../docs/leaderboard.md#long-running-agents-and-timeouts),
choose `--mode sync`. The SDK sends heartbeats while your agent waits.
Set a timeout on the API request itself to handle an unresponsive provider.

## LeRobot checkpoint

For an RGB and state model, use your LeRobot interpreter and the local
checkpoint directory. Use a custom policy for tactile models.

Sync uses LeRobot's `select_action`. Async uses the full output of
`predict_action_chunk` with the [shared timing rules](../../docs/policy-sdk.md#action-timing).
The evaluator uses the returned row count, even when the checkpoint's
`n_action_steps` would shorten playback in Sync. Diffusion policies receive
a history of the latest delivered observations, padded with the first frame
at reset.

```bash
dexjoco2-leaderboard check-policy \
  --policy-python /path/to/lerobot/bin/python \
  --checkpoint /path/to/pretrained_model --policy-device cuda:0
```

A right-arm-only model can be tested with `--task insert_usb`. A scored run
requires support for both single-arm and two-arm tasks.

After the check, use the same policy options for a [short trial](../../docs/leaderboard.md#2-try-a-short-evaluation)
or a [scored evaluation](../../docs/leaderboard.md#4-run-an-evaluation).
