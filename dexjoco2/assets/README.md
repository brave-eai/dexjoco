# Simulation assets

[Robots](robots/README.md) · [Task objects and workspaces](tasks/README.md) · [Source credits](../ASSET_CREDITS.md)

## Git LFS

Install Git LFS, then download the simulation assets from `dexjoco2/`.

```bash
git lfs install --local
git lfs pull --include="$(git rev-parse --show-prefix)assets/**" --exclude=""
```

For a code-only checkout, set `GIT_LFS_SKIP_SMUDGE=1` when cloning. To fetch
only the USB scene and shared dependencies in a DexJoCo2 checkout, run

```bash
assets="$(git rev-parse --show-prefix)assets"
git lfs pull --include="${assets}/tasks/insert_usb/**,${assets}/robots/**,${assets}/environment/shared/**" --exclude=""
python tools/assets/check_assets.py --task insert_usb
```

For other scenes, include all referenced task directories, the robot and shared
resources. See [installation](../docs/installation.md#resource-paths) for path overrides.

## Environment appearances

The [shared library](environment/shared/) stores textures by SHA-256, with material
definitions, scales and source metadata in adjacent directories. Only environment
assets reference this library. Each object's `appearances/catalog.json` lists
its choices.

Each task's `environment/shared/appearance_dependencies.json` lists shared files
for base and optional looks. The [asset check](../examples/README.md#check-assets)
verifies dependencies and detects duplicate textures. The [scene fingerprint](../src/dexjoco2/simulation/assets.py)
includes these dependencies and **every file in the task asset directory**.
Editing a README or source note can therefore produce a replay warning. Inspect
the changed paths before attributing a difference to geometry or physics.

## Before committing assets

[Git attributes](../.gitattributes) select LFS for textures, meshes, binary USD,
Blender, CAD and NumPy assets. Keep USDA in plain Git, at most 1 MiB per file.
Store large geometry arrays in separate USDC files.

After staging all changed layers, check the index. To check each commit on the
branch, substitute the appropriate base for `origin/main`.

```bash
python3 tools/repo/check_asset_lfs.py
python3 tools/repo/check_asset_lfs.py --range origin/main..HEAD
```

Each commit in the range must pass. After changing Git attributes, fetch the full
files and use `git add --renormalize` on the affected paths. Keep the Git LFS
pre-push hook enabled to upload the objects.
