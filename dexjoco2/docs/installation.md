# Installation

[Documentation](README.md) · [Collection](collection.md) · [Replay](replay.md)

Run commands from `dexjoco2/`. For CPU access to recordings, see
[offline data tools](#offline-data-tools). For policy training, see
[the LeRobot setup](../tools/training/README.md#1-set-up-the-environments-and-policies).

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

If you created this environment before the `dexjoco2-*` commands were added,
run `python -m pip install -e .` once from the `dexjoco2/` checkout you want to use.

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
- **Replay cannot find a demonstration** — Try `dexjoco2-demo --headless` with the bundled sample, or supply a local episode to `dexjoco2-replay` with `--input`.

### Run the tests

The CPU tests require Python 3.11 and the [Git LFS assets](../assets/README.md#git-lfs).

```bash
python -m pip install -e '.[dev]'
python -m pytest
```

## Offline data tools

To read recordings on CPU, install the package in a Python 3.11 environment.
You can set `GIT_LFS_SKIP_SMUDGE=1` when cloning to skip the simulation assets.

```bash
python -m pip install -e .
```

Try the bundled USB insertion recording or [download a Raw task](../tools/data/public_dataset/README.md).

```bash
episode=$(mktemp -d)
python -m zipfile -e examples/data/insert_usb.zip "$episode"
python examples/inspect_episode.py --input "$episode"
```

## Teleoperation hardware

### Install the official SDK

Install the [Sharpa v1.2.0 SDK](../third_party/README.md) to collect demonstrations
with **Manus Metaglove Pro Haptics** or decode raw Manus packets from debug
recordings. Use Linux `unzip` to preserve executable permissions.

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

The Manus client reads hand poses from the gloves. The collection launcher
builds it on first use. To check the build before connecting the gloves, run

```bash
conda activate dexjoco2
dexjoco2-manus --sdk-root "$sdk" --build-only
```

For a custom Eigen installation set `EIGEN3_INCLUDE_DIR` to the directory containing
`Eigen/Core`.

Before live use, follow **Calibration (Manus glove)** in the extracted SDK's
`README.md`. For each operator and glove pair, replace the examples in
`$sdk/client/` with your own `Calibration_left.mcal` and `Calibration_right.mcal`.

Pair the trackers with SteamVR and start SteamVR. List devices and copy the
[configuration template](../teleop.example.toml) once.

```bash
dexjoco2-vive --list-devices
cp -n teleop.example.toml teleop.local.toml
```

Set `right_serial` and `left_serial` under `[vive]` to unique serial substrings.
Only the right tracker must be online for a right-hand task. Under `[paths]` you can
override `isaac_python`, `retarget_python` and `sdk_root`. Relative paths resolve from
the TOML file and `~` is supported. Keep this file local. Run hand retargeting
and Isaac Sim on the same Linux host for timestamp checks.

```bash
dexjoco2-collect --task insert_usb --dry-run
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

For a wheel installation, point `DEXJOCO2_RESOURCE_ROOT` at the directory containing
`assets/` and `src/dexjoco2/tasks/<task>/scene.usda`. Keep `examples/data/insert_usb.zip`
there for `dexjoco2-demo`.
