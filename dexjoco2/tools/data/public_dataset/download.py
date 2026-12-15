"""Install selected packages, checking each archive before extraction."""
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from .archives import INDEX, MANIFEST, PACKAGES, archive, extract, parse_manifest, task_name, uuid_text, verify
from .assemble_tactile import assemble


def hub_source(repo_id, revision):
    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as exc:
        raise ValueError("Install huggingface-hub or the DexJoCo2 dataset extra") from exc

    commit = HfApi().dataset_info(repo_id, revision=revision).sha
    if not commit:
        raise ValueError("Unable to resolve dataset revision")
    print(f"Using {repo_id} at {commit}", flush=True)

    def get(name):
        return Path(hf_hub_download(repo_id=repo_id, repo_type="dataset",
                                    revision=commit, filename=name))
    return get


def assemble_task(root, task):
    """Combine one previously downloaded task, leaving the original packages intact."""
    task = task_name(task)
    core = root / "core" / task
    tactile = root / "tactile" / task
    dest = root / "assembled" / task
    if dest.parent.is_symlink() or dest.is_symlink() or dest.exists():
        raise FileExistsError(f"Cannot create {dest}. Check for an existing directory or symlink.")
    ids = {uuid_text(p.name) for p in core.iterdir() if p.is_dir()}
    if not ids or ids != {p.name for p in tactile.iterdir() if p.is_dir()}:
        raise ValueError(f"Mismatched or empty core and tactile packages for {task}")
    dest.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)
        for uid in sorted(ids):
            assemble(core / uid, tactile / uid, stage / uid)
        stage.rename(dest)
    print(f"{task}: {len(ids)} episodes assembled", flush=True)


def download(get, output, tasks, packages, *, assemble_tactile=False):
    packages = list(dict.fromkeys(packages))
    if not packages or set(packages) - set(PACKAGES):
        raise ValueError("Choose at least one valid dataset package")
    manifest = get(MANIFEST)
    hashes, available = parse_manifest(manifest)
    selected = sorted(set(tasks or available))
    if not set(selected) <= available:
        raise ValueError(f"Unknown tasks: {sorted(set(selected) - available)}")
    if assemble_tactile and not {"core", "tactile"} <= set(packages):
        raise ValueError("Assembly requires both core and tactile")
    if any(not p.startswith("rgb_") for p in packages) and not shutil.which("zstd"):
        raise ValueError("Install the zstd executable to unpack .tar.zst archives")
    output.mkdir(parents=True, exist_ok=True)
    groups = packages + (["assembled"] if assemble_tactile else [])
    for group in ["metadata", *groups]:
        folder = output / group
        if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
            raise ValueError(f"Expected a regular directory at {folder}")
    for group in groups:
        for task in selected:
            dest = output / group / task
            if dest.exists() or dest.is_symlink():
                raise FileExistsError(f"{dest} already exists. Select only missing packages or use a new output.")
    local = output / MANIFEST
    if local.exists() and local.read_bytes() != manifest.read_bytes():
        raise ValueError("Dataset checksums changed. Choose a new output directory.")
    if not local.exists():
        with TemporaryDirectory(dir=output) as tmp:
            stage = Path(tmp)
            for name in sorted(INDEX):
                source = get(name)
                verify(source, hashes[name])
                shutil.copyfile(source, stage / Path(name).name)
            shutil.copyfile(manifest, stage / local.name)
            stage.rename(local.parent)
    for name in INDEX:
        verify(output / name, hashes[name])
    for task in selected:
        with TemporaryDirectory(dir=output) as tmp:
            stage = Path(tmp)
            ids = None
            for package in packages:
                name = archive(package, task)
                print(f"Installing {name}", flush=True)
                source = get(name)
                verify(source, hashes[name])
                found = extract(source, stage, package, task)
                if ids is not None and ids != found:
                    raise ValueError(f"Mismatched UUID sets for {task}")
                ids = found
            if assemble_tactile:
                assemble_task(stage, task)
            for group in groups:
                (output / group).mkdir(exist_ok=True)
                (stage / group / task).rename(output / group / task)
            print(f"{task}: {len(ids)} episodes installed", flush=True)
