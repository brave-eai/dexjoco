# Choose a Leaderboard policy

Run these commands from `dexjoco2/` in the [evaluation environment](../../docs/leaderboard.md#1-prepare-the-environment).
The examples hold the current pose so you can test the connection before using
your own model. Choose **one** of the following options.

If Bubblewrap is unavailable, add `--trusted-local` to `check-policy` and
`evaluate` for your own trusted code. This runs the policy with your account's
permissions. See [policy isolation](../../docs/leaderboard.md#choose-how-to-run-your-policy).

## Policy directory

Start with the [PyTorch example](torch_policy/policy.py). Put `policy.py`, any
local modules, configuration and weights in one directory. Keep logs, secrets
and evaluation outputs elsewhere. The sandbox mounts the directory read-only.
Use regular files without symlinks.

```bash
dexjoco2-leaderboard check-policy \
  --policy-dir examples/leaderboard/torch_policy --policy-device cuda:0
```

## Single Python file

Use `--policy-script` in place of `--policy-dir` for a self-contained policy.

```bash
dexjoco2-leaderboard check-policy --policy-script examples/leaderboard/rgb_policy.py
```

| Example | Options to add for the check |
| --- | --- |
| [Hold the current pose](hold_policy.py) | No extra options |
| [RGB and state](rgb_policy.py) | No extra options |
| [Finger wrench and deformation maps](tactile_policy.py) | `--finger-wrench 120 --deform-map 60` |
| [Return several actions at once](action_chunk_policy.py) | No extra options |
| [Update planned actions during execution](async_policy.py) | `--mode real_time_async` |

## API agents

For a trusted agent calling an external model, set the token in a local environment variable (here `MODEL_API_KEY`). Add the following flags to both `check-policy` and `evaluate`.

```bash
--api-model provider/model-revision --api-key-env MODEL_API_KEY
```

The policy reads `DEXJOCO_API_MODEL` and, if requested, `DEXJOCO_API_KEY`. Use the same pinned revision throughout. The model identifier is public. Never put credentials in the identifier, project or logs. This option enables host networking, including access to local services. Use only permitted observations and make remote decisions during prediction. Async counts network and provider latency.

## LeRobot checkpoint

For an RGB and state model, use your LeRobot interpreter and the local
checkpoint directory. Use a custom policy for tactile models.

```bash
dexjoco2-leaderboard check-policy \
  --policy-python /path/to/lerobot/bin/python \
  --checkpoint /path/to/pretrained_model --policy-device cuda:0
```

A right-arm-only model can be tested with `--task insert_usb`. A scored run
requires support for both single-arm and two-arm tasks.

After the check, use the same policy options for a [short trial](../../docs/leaderboard.md#2-try-a-short-evaluation)
or a [scored evaluation](../../docs/leaderboard.md#4-run-an-evaluation).
