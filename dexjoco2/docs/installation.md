# Installation

[Documentation](README.md) · [Collection](collection.md) · [Replay](replay.md)

Run commands from the DexJoCo2 root. For offline reading, go to [offline data tools](#offline-data-tools).
Simulation and replay need the asset files. Install the [vendor SDK](../third_party/README.md)
for live teleoperation or for decoding raw Manus packets from debug recordings.
Reading the public dataset and replaying episodes work without it.

## Simulation environment

Use Linux x86-64, Python 3.11 and a compatible NVIDIA RTX GPU and driver.
Check the [Isaac Sim 5.1 requirements](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html)
for Ubuntu 22.04 or 24.04. The pip installation needs glibc 2.35 or newer.
Allow space for the simulator, extensions, asset files and shader cache.

### Conda

Install Git LFS and Conda, then use the [environment file](../environment.yml).

```bash
conda env create -f environment.yml
conda activate dexjoco2
python -m pip check
git lfs install --local
git lfs pull --include="$(git rev-parse --show-prefix)assets/**" --exclude=""
```

Conda installs Python and pip, then pip installs the editable project with its
`sim`, `teleop` and `collection` extras. The project pins Isaac Sim 5.1.0,
Isaac Lab 2.3.2.post1 and PyTorch 2.7.0 with CUDA 12.8 wheels. The environment
selects `packaging=23.0` for Isaac Sim. The first launch may prompt for NVIDIA
terms and download extensions. No separate Isaac Lab checkout is needed.

### Existing Python 3.11 environment

Use a clean environment without an Isaac Lab source install. Run the following
instead of the Conda installation and fetch the assets with Git LFS as above.

```bash
python -m pip install -c constraints.txt -e '.[sim,teleop,collection]' \
  --extra-index-url https://pypi.nvidia.com \
  --extra-index-url https://download.pytorch.org/whl/cu128
python -m pip check
```

See the [project dependencies](../pyproject.toml), [tested constraints](../constraints.txt),
[Isaac Lab package](https://pypi.org/project/isaaclab/2.3.2.post1/)
and [Isaac Sim pip guide](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html).
If an existing build tool conflicts with the pinned packaging version, use the clean Conda environment.

## Check the installation

```bash
python tools/assets/check_assets.py --task insert_usb
python tools/assets/view_scene.py --task insert_usb --headless --play --steps 120
```

The first command checks scene references and assemblies without running physics.
Look for `ASSETS_PASS` and `SHARED_ROBOTS_PASS`. The second launches the simulator
for a short run. Omit `--headless --play --steps 120` for an interactive, paused scene.

- **Missing meshes or textures** — Check `git lfs status` and repeat the [asset download](../assets/README.md#git-lfs). A small text pointer cannot be loaded as a model.
- **Renderer fails to start** — Check `nvidia-smi` and run the [compatibility checker](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_workstation.html#isaac-sim-compatibility-checker) with `isaacsim isaacsim.exp.compatibility_check`. Use headless mode on machines without a display.
- **Replay cannot find a demonstration** — Try `python examples/replay_demo.py --headless` with the bundled sample, or supply a local episode to `scripts/replay_data.py` with `--input`.

### Run the tests

Use Python 3.11 from the DexJoCo2 directory with the [Git LFS assets](../assets/README.md#git-lfs)
available locally. The tests read the bundled USB recording and the TacMap-LI
tables. They run on CPU without Isaac Sim, a vendor SDK, tracking devices or
a dataset download.

```bash
python -m pip install -c constraints.txt -e '.[test]'
python -m pytest
```

For full USD scene checks and a simulation run, use the commands under
[Check the installation](#check-the-installation).

## Offline data tools

For the public dataset, follow the [dataset guide](../tools/data/public_dataset/README.md)
to install `.[dataset]` and download selected tasks or modalities.

For a machine that only reads recordings, install the collection extra in a clean
Python 3.11 environment. You can set `GIT_LFS_SKIP_SMUDGE=1` when cloning to skip
the simulation assets. The bundled USB recording works without a dataset download.

```bash
python -m pip install -c constraints.txt -e '.[collection]'
python -m pip check
episode=$(mktemp -d)
python -m zipfile -e examples/data/insert_usb.zip "$episode"
python examples/inspect_episode.py --input "$episode"
```

No simulator, GPU, trackers or SDK are required for this reader.

## Teleoperation hardware

### Install the official SDK

Only Manus Metaglove Pro Haptics is supported here. Read the
[Sharpa v1.2.0 release notes](https://github.com/sharpa-robotics/sharpa-manus-sdk/releases/tag/v1.2.0)
and the [vendor setup notes](../third_party/README.md). From `dexjoco2/`, install
the release asset into a new directory. The ZIP includes the client sources,
static protobuf library, compiler and Retargeting V5.0. Use Linux `unzip` to
preserve executable permissions.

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

### Prepare the worker

Use the environment file from that SDK to create a separate Python 3.10 environment.

```bash
conda env create -f "$sdk/retargeting_alg_release_V5.0/environment.yml"
conda run -n sharpa_retarget python -m pip install ./src
conda run -n sharpa_retarget python -m dexjoco2.teleop.retarget_manus --help
```

If the SDK environment already exists, run just the last two commands.
[The worker package](../src/pyproject.toml) includes the shared protocol modules.
Reinstall it after changing those modules or the worker. Keep the main project's
Python 3.11 constraints out of this environment.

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
