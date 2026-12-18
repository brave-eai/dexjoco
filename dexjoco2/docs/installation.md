# Installation

[Documentation](README.md) · [Collection](collection.md) · [Replay](replay.md)

Run commands from `dexjoco2/`.

## Simulation environment

Use Linux x86-64, Python 3.11 and a compatible NVIDIA RTX GPU and driver.
Check the [Isaac Sim 5.1 requirements](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html)
for Ubuntu 22.04 or 24.04. The pip installation needs glibc 2.35 or newer.
Install Git LFS, then choose Conda or an existing Python 3.11 environment.

### Conda

```bash
conda env create -f environment.yml
conda activate dexjoco2
```

### Existing Python 3.11 environment

```bash
python -m pip install -e '.[sim,teleop]' \
  --extra-index-url https://pypi.nvidia.com \
  --extra-index-url https://download.pytorch.org/whl/cu128
python -m pip check
```

If you encounter a `packaging` version conflict, use [Conda](#conda).

### Download simulation assets

```bash
git lfs install --local
git lfs pull --include="$(git rev-parse --show-prefix)assets/**" --exclude=""
```

## Check the installation

```bash
python tools/assets/check_assets.py --task insert_usb
python tools/assets/view_scene.py --task insert_usb --headless --play --steps 120
```

The first command checks scene references and assemblies without running physics.
Look for `ASSETS_PASS` and `SHARED_ROBOTS_PASS`. The second launches the simulator
for a short run. Omit `--headless --play --steps 120` for an interactive, paused scene.

- **Missing meshes or textures** — Check `git lfs status` and repeat the [asset download](../assets/README.md#git-lfs).
- **Renderer fails to start** — Check `nvidia-smi` and run the [compatibility checker](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_workstation.html#isaac-sim-compatibility-checker) with `isaacsim isaacsim.exp.compatibility_check`. Use headless mode on machines without a display.
- **Replay cannot find a demonstration** — Try `python examples/replay_demo.py --headless` with the bundled sample, or supply a local episode to `scripts/replay_data.py` with `--input`.

### Run the tests

The CPU tests require Python 3.11 and the [Git LFS assets](../assets/README.md#git-lfs).

```bash
python -m pip install -e '.[dev]'
python -m pytest
```

## Offline data tools

The offline data tools have few dependencies and require no simulator,
teleoperation software or simulation assets. Set `GIT_LFS_SKIP_SMUDGE=1` when
cloning to skip the simulation assets. In a Python 3.11 environment, run

```bash
pip install -e .
```

To work with the public dataset, download it using the
[dataset guide](../tools/data/public_dataset/README.md).

You can try the tools first with the bundled USB insertion recording.
No separate download is needed.

```bash
episode=$(mktemp -d)
python -m zipfile -e examples/data/insert_usb.zip "$episode"
python examples/inspect_episode.py --input "$episode"
```

## Teleoperation hardware

### Install the official SDK

Install the SDK for live teleoperation or to decode raw Manus packets from debug recordings.

Only Manus Metaglove Pro Haptics is supported here. Read the
[Sharpa v1.2.0 release notes](https://github.com/sharpa-robotics/sharpa-manus-sdk/releases/tag/v1.2.0)
and the [vendor setup notes](../third_party/README.md). Use Linux `unzip` to preserve executable permissions.

```bash
sudo apt install curl unzip build-essential pkg-config libeigen3-dev libzmq3-dev libncurses-dev procps
sdk=third_party/sharpa-manus-sdk-1.2.0
(
  set -e
  if [ -e "$sdk" ] || [ -L "$sdk" ]; then echo "Already exists: $sdk"; exit 1; fi
  tmp=$(mktemp -d)
  curl -fL https://github.com/sharpa-robotics/sharpa-manus-sdk/releases/download/v1.2.0/sharpa-manus-sdk-manus-pro-haptics.zip -o "$tmp/sdk.zip"
  echo "aac0503500dabf9513abe30172af2cc109d804eaab1f531e35ffb7a57c952543  $tmp/sdk.zip" | sha256sum -c -
  unzip -q "$tmp/sdk.zip" -d "$tmp"
  mv -T "$tmp/sharpa-manus-sdk" "$sdk"
  rm "$tmp/sdk.zip"
  rmdir "$tmp"
)
```

For an external installation, set `sdk` to the absolute path of the extracted
directory containing `client/` and `retargeting_alg_release_V5.0/`. Export
`DEXJOCO2_SDK_ROOT="$sdk"` in each terminal that runs a standalone script.
The collection launcher also accepts `--sdk-root` or a local TOML setting.

### Set up hand retargeting

The retargeting worker converts hand skeleton data from Manus gloves
into joint commands for the simulated robotic hands.
It runs in a separate Python 3.10 environment required by the Sharpa SDK.

```bash
conda env create -f "$sdk/retargeting_alg_release_V5.0/environment.yml"
conda run -n sharpa_retarget python -m pip install ./src
conda run -n sharpa_retarget python -m dexjoco2.teleop.retarget_manus --help
```

If the SDK environment already exists, run just the last two commands.

### Build the client and bind trackers

Build the UTC-corrected client in the simulation environment. This check does
not contact hardware or modify the SDK. You can skip the vendor's `make` step.

```bash
conda activate dexjoco2
python scripts/teleop/start_manus.py --sdk-root "$sdk" --build-only
```

For a custom Eigen installation set `EIGEN3_INCLUDE_DIR` to the directory containing
`Eigen/Core`. The launcher also builds the client on first use.

Before live use, follow **Calibration (Manus glove)** in the extracted SDK's
`README.md`. Calibrate each operator and glove pair and place the resulting
`Calibration_left.mcal` and `Calibration_right.mcal` in `$sdk/client/`.
The supplied example calibrations are not personal calibrations.

Pair the trackers with SteamVR and start SteamVR. List devices and create the local
configuration once.

```bash
python scripts/teleop/send_vive_pose.py --list-devices
cp -n scripts/teleop/teleop.example.toml teleop.local.toml
```

Set `right_serial` and `left_serial` under `[vive]` to unique serial substrings.
Only the right tracker must be online for a right-hand task. Under `[paths]` you can
override `isaac_python`, `retarget_python` and `sdk_root`. Relative paths resolve from
the TOML file and `~` is supported. Keep this file local. Run the worker and Isaac
on the same Linux host so their input clocks can be checked.

```bash
python scripts/start_collection.py --task insert_usb --dry-run
```

Check that the printed commands use the intended SDK and both Python environments.
The dry run checks paths only. Follow the [collection guide](collection.md) for
the live session.

## Resource paths

| Variable | Default |
| --- | --- |
| `DEXJOCO2_RESOURCE_ROOT` | Source checkout. Set it explicitly for an installed wheel. |
| `DEXJOCO2_OUTPUT_ROOT` | `outputs/` under the checkout, or under the working directory for a wheel |
| `DEXJOCO2_SDK_ROOT` | `third_party/sharpa-manus-sdk-1.2.0` under the resource root |

Preserve the relative layout of `assets/` and `src/dexjoco2/tasks/<task>/scene.usda`.
The [runtime](../src/dexjoco2/paths.py) uses both paths. The wheel omits large assets,
the vendor SDK and checkout-only scripts and tools.
