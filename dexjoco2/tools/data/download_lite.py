"""Download DexJoCo2 LeRobot by task and video modality, or select tasks from a local Lite export."""
import argparse
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

from .public_dataset.archives import digest, task_name, verify

MANIFEST = "checksums.json"
GROUPS = ("rgb", "tactile", "randomized")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def write_manifest(root):
    files = {str(p.relative_to(root)): digest(p) for p in sorted(root.rglob("*"))
             if p.is_file() and p != root / MANIFEST}
    write_json(root / MANIFEST, files)


def primary_group(report):
    """Single-package exports use canonical camera names even for randomized RGB."""
    packages = report.get("source_packages") or ()
    return "randomized" if "rgb_randomized" in packages and "rgb_standard" not in packages else "rgb"


def group(key, primary="rgb"):
    if key.startswith("observation.images.tactile_"):
        return "tactile"
    if key.startswith("observation.images.randomized_"):
        return "randomized"
    return primary


def select_files(manifest, modalities, *, primary="rgb"):
    available = set()
    files = {}
    for name, checksum in manifest.items():
        path = Path(name)
        if (not path.parts or path.parts[0] not in ("data", "meta", "videos", "provenance", "reset", "conversion_progress.json")
                or not re.fullmatch(r"[a-zA-Z0-9_./-]+", name) or path.is_absolute()
                or ".." in path.parts or str(path) != name):
            raise ValueError(f"Invalid Lite path {name!r}")
        if path.parts[0] == "videos":
            if len(path.parts) < 3 or path.suffix != ".mp4":
                raise ValueError(f"Invalid video path {name!r}")
            modality = group(path.parts[1], primary)
            available.add(modality)
            if modality not in modalities:
                continue
        files[name] = checksum
    if missing := set(modalities) - available:
        raise ValueError(f"Missing video modalities: {sorted(missing)}")
    return files


def project_metadata(root, task, modalities):
    """Remove omitted streams from every LeRobot index so offline readers only seek local files."""
    import pyarrow.parquet as pq

    info_path, stats_path = root / "meta/info.json", root / "meta/stats.json"
    report_path = root / "provenance/conversion_report.json"
    info, stats, report = (json.loads(p.read_text()) for p in (info_path, stats_path, report_path))
    if (report.get("dataset_variant") != "lite-v1" or report.get("passed") is not True
            or report.get("task_name") != task):
        raise ValueError(f"Expected validated Lite data for {task}")
    features = info["features"]
    primary = primary_group(report)
    omitted = {k for k, v in features.items() if v["dtype"] == "video" and group(k, primary) not in modalities}
    if not omitted:
        return set()
    for key in omitted:
        del features[key]
        stats.pop(key, None)
    changed = {report_path, info_path, stats_path}
    for path in (root / "meta/episodes").glob("*/*.parquet"):
        changed.add(path)
        with pq.ParquetFile(path) as parquet:
            columns = [k for k in parquet.schema_arrow.names
                       if not (k.startswith(("videos/", "stats/")) and k.split("/")[1] in omitted)]
            table = parquet.read(columns=columns).replace_schema_metadata(None)
        pq.write_table(table, path, compression="zstd")
    report["stored_features"] = list(features)
    report["installed_modalities"] = sorted(modalities)
    for camera in list(report["camera_map"]):
        if f"observation.images.{camera}" in omitted:
            del report["camera_map"][camera]
    if "black_cameras" in report:
        report["black_cameras"] = [c for c in report["black_cameras"] if c in report["camera_map"]]
    # source_packages and source_* hashes still describe the original conversion.
    if "tactile" not in modalities:
        report.update(tactile_units=None, tactile_encoding=None, array_storage="float32 wrench per side")
        for row in report["converted"]:
            row.pop("gray_sha256", None)
            row["tactile"]["included_in_lerobot_features"] = False
    for path, value in ((info_path, info), (stats_path, stats), (report_path, report)):
        write_json(path, value)
    return changed


def install(source, output, task, modalities, *, revision=None):
    """Read either a local release directory or one pinned Hub dataset revision."""
    task = task_name(task)
    dest = output / task
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp) / "dataset"
        if revision is None:
            src = Path(source) / task
        else:
            from huggingface_hub import hf_hub_download, snapshot_download

            options = dict(repo_id=source, repo_type="dataset", revision=revision, local_dir=Path(tmp) / "download")
            src = options["local_dir"] / task
            hf_hub_download(filename=f"{task}/{MANIFEST}", **options)
        manifest = json.loads((src / MANIFEST).read_text())
        primary = "rgb"
        report = "provenance/conversion_report.json"
        # A single unprefixed camera set is ambiguous. Fetch its small report before any videos.
        if (report in manifest and any(k.startswith("videos/observation.images.ego/") for k in manifest)
                and not any(k.startswith("videos/observation.images.randomized_") for k in manifest)):
            if revision is not None:
                hf_hub_download(filename=f"{task}/{report}", **options)
            verify(src / report, manifest[report])
            primary = primary_group(json.loads((src / report).read_text()))
        files = select_files(manifest, modalities, primary=primary)
        if revision is not None:
            snapshot_download(allow_patterns=[f"{task}/{name}" for name in files], **options)
        for name, checksum in files.items():
            path = stage / name
            path.parent.mkdir(exist_ok=True, parents=True)
            if revision is None:
                shutil.copyfile(src / name, path)
            else:
                (src / name).rename(path)
            verify(path, checksum)
        for path in project_metadata(stage, task, modalities):
            files[str(path.relative_to(stage))] = digest(path)
        write_json(stage / MANIFEST, files)
        stage.rename(dest)
    print(f"Installed {dest} ({', '.join(modalities)})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--repo-id", help="Hugging Face dataset ID, e.g. DexJoCo/DexJoCo2-LeRobot")
    source.add_argument("--local", type=Path)
    parser.add_argument("--revision")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", type=task_name, required=True)
    parser.add_argument("--modalities", nargs="+", choices=GROUPS, default=["rgb", "tactile"],
                        help="Choose any combination of standard RGB (rgb), randomized RGB (randomized) and tactile.")
    args = parser.parse_args()
    if args.local and args.revision:
        parser.error("--revision requires --repo-id")
    revision = None
    if args.repo_id:
        from huggingface_hub import HfApi
        revision = HfApi().dataset_info(args.repo_id, revision=args.revision).sha
        if not revision:
            raise ValueError("Cannot pin dataset revision")
        print(f"Using {args.repo_id} at {revision}", flush=True)
    for task in dict.fromkeys(args.tasks):
        install(args.local or args.repo_id, args.output, task, args.modalities, revision=revision)


if __name__ == "__main__":
    main()
