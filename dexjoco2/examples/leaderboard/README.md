# Connect your policy to the DexJoCo2 Leaderboard

After [setup](../../docs/leaderboard.md#1-prepare-the-environment), choose the
example that matches your policy. Run it from `dexjoco2/` and use the same
options for a [short trial](../../docs/leaderboard.md#2-try-a-short-evaluation)
or [scored run](../../docs/leaderboard.md#4-run-an-evaluation).

For a separate Python environment, add `--policy-python /path/to/env/bin/python`.
If Bubblewrap is unavailable, see [isolation options](../../docs/leaderboard.md#choose-how-to-run-your-policy).

## Policy directory

Try the [PyTorch example](torch_policy/), then replace its path with
[your own policy directory](../../docs/policy-sdk.md#1-prepare-your-policy-directory).

```bash
dexjoco2-leaderboard check-policy \
  --policy-dir examples/leaderboard/torch_policy --policy-device cuda:0
```

## Single Python file

```bash
dexjoco2-leaderboard check-policy --policy-script examples/leaderboard/hold_policy.py
```

Swap the filename and add the options for your example.

| File | What it demonstrates | Extra options |
| --- | --- | --- |
| [hold_policy.py](hold_policy.py) | Hold the current pose | None |
| [rgb_policy.py](rgb_policy.py) | Read RGB and state | None |
| [tactile_policy.py](tactile_policy.py) | Read both tactile inputs | `--finger-wrench 120 --deform-map 60` |
| [action_chunk_policy.py](action_chunk_policy.py) | Return a full plan | `--mode real_time_async` |
| [async_policy.py](async_policy.py) | Revise streamed targets | `--mode real_time_async` |

## API agents

Set `MODEL_API_KEY` in your environment. These flags allow network access,
including local services. The model name is public. Keep keys out of files,
names and logs.

```bash
dexjoco2-leaderboard check-policy --policy-dir /path/to/my_agent \
  --api-model provider/model-revision --api-key-env MODEL_API_KEY --mode sync
```

Your policy receives `DEXJOCO_API_MODEL` and `DEXJOCO_API_KEY`. Use the same
model version throughout the run. For [long predictions](../../docs/policy-sdk.md#long-predictions),
Sync pauses the simulation while the API responds.

## LeRobot checkpoint

Use the LeRobot interpreter and a local RGB and state checkpoint.
[Tactile models need an adapter](../../docs/policy-sdk.md).

```bash
dexjoco2-leaderboard check-policy \
  --policy-python /path/to/lerobot/bin/python \
  --checkpoint /path/to/pretrained_model --policy-device cuda:0
```

For a right-arm-only model, add `--task insert_usb`. Scored runs require
both single-arm and two-arm control.

Sync follows the checkpoint’s action settings. [Async](../../docs/policy-sdk.md#action-timing)
uses the full predicted sequence when available.
