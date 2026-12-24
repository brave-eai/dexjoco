"""Rebuild the public timing reference and initialization pack from DexJoCo2 Raw."""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

from .bundle import DATA, HZ, RULES, canonical, digest, parse, time_limit


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def resource_lock(root):
    """Hash installed payloads, including randomized variants and native success logic."""
    src = root / "src/dexjoco2"
    assets = root / "assets"
    files = [p for p in assets.rglob("*") if p.is_file() and p.suffix not in ("", ".md", ".txt")
             and not any(part.startswith(".") for part in p.relative_to(assets).parts)]
    if not files:
        raise ValueError(f"Missing assets under {root}")
    code = [src / "replay/randomization.py", src / "replay/cameras.py",
            root / "tools/dexjoco2_common/tacmap_image.py"]
    for group in ("control", "randomization", "robots", "sensors", "simulation", "tasks"):
        code.extend(p for p in (src / group).rglob("*") if p.suffix in (".py", ".json", ".toml", ".usda"))

    def fingerprint(paths):
        return digest({p.relative_to(root).as_posix(): file_hash(p) for p in sorted(paths)})

    return {"assets_sha256": fingerprint(files), "native_sha256": fingerprint(code)}


def success_ticks(metadata, start, end):
    success = metadata["success_sim_time"]
    if (metadata["success"] is not True or metadata["end_reason"] != "success"
            or metadata["physics_hz"] != HZ or not math.isfinite(end)
            or not start < success <= end + 1e-6):
        raise ValueError(f"Invalid successful demonstration: {metadata['episode_id']}")
    ticks = (success - start) * HZ
    if round(ticks) < 1 or abs(ticks - round(ticks)) > 0.003:
        raise ValueError(f"Off-grid success time: {metadata['episode_id']}")
    return round(ticks)


def fixture_from_episode(meta, episode, start, sides):
    from dexjoco2.data.initialization import read_initialization, validate_prelude
    from dexjoco2.simulation.camera_calibration import validate_configuration

    prelude = read_initialization(episode)
    validate_prelude(prelude, physics_hz=HZ, first_sim_time=start, active_sides=sides)
    camera = validate_configuration(meta["camera_configuration"])
    if (tuple(camera["resolution"]) != tuple(reversed(RULES["rgb_shape_hwc"][:2]))
            or meta["data_fps"] != RULES["control_hz"]
            or meta["simulation_configuration"]["isaacsim_version"] != RULES["isaacsim"] + ".0"):
        raise ValueError(f"Unexpected fixture settings: {meta['episode_id']}")
    # Do not include demonstration layouts, object poses, scored actions or images.
    keys = ["episode_id", "task_name", "operation_mode", "camera_configuration", "robot_frames",
            "simulation_configuration", "request_controller", "physics_hz", "data_fps"]
    if meta["task_name"] == "cabinet_retrieval":
        keys.append("retrieval_region")
    return {"metadata": {k: meta[k] for k in keys},
            "initialization": {k: v.tolist() for k, v in prelude.items()}}


def scan_raw(raw):
    import zarr
    from dexjoco2.tasks import TASK_MAPPING

    annotations = parse((raw / "metadata/tasks.json").read_bytes())
    tasks = {row["task"]: row for row in annotations}
    if (len(annotations) != 18 or tasks.keys() != TASK_MAPPING.keys()
            or {p.name for p in (raw / "core").iterdir() if p.is_dir()} != tasks.keys()):
        raise ValueError("Unexpected Raw task set")
    catalog = {"raw_checksums_sha256": file_hash(raw / "metadata/checksums.sha256"), "tasks": {}}
    fixtures = {}
    for name, spec in sorted(TASK_MAPPING.items()):
        annotation = tasks[name]
        paths = sorted((raw / "core" / name).glob("*/metadata.json"))
        if len(paths) != 100 or annotation["episodes"] != 100 or annotation["operation_mode"] != spec.mode:
            raise ValueError(f"{name}: expected 100 demonstrations in {spec.mode} mode")
        durations = {}
        for path in paths:
            meta = parse(path.read_bytes())
            if (meta["episode_id"] != path.parent.name or meta["task_name"] != name
                    or meta["operation_mode"] != spec.mode):
                raise ValueError(f"Unexpected identity at {path}")
            episode = zarr.open(str(path.parent / "episode.zarr"), mode="r")
            start = float(episode["data/observation/sim_time"][0])
            end = float(episode["final_observation/observation/sim_time"][()])
            durations[meta["episode_id"]] = success_ticks(meta, start, end)
            if path == paths[0]:
                fixtures[name] = fixture_from_episode(meta, episode, start, spec.active_sides)
                raw_scene = meta["scene_sha256"]
                if catalog.setdefault("hand_joint_names", meta["hand_joint_names"]) != meta["hand_joint_names"]:
                    raise ValueError(f"{name}: hand joint order differs")
        ticks = list(durations.values())
        cameras = ["ego"]
        if name != "cabinet_retrieval":
            cameras.extend(f"wrist_{s}" for s in spec.active_sides)
        catalog["tasks"][name] = {
            "operation_mode": spec.mode, "posture": spec.posture, "cameras": cameras,
            "instruction": annotation["instruction"], "human_ticks": ticks,
            "durations_sha256": digest(durations), "limit_s": time_limit(ticks),
            "fixture_id": paths[0].parent.name, "fixture_sha256": digest(fixtures[name]),
            "raw_scene_sha256": raw_scene,
        }
    return catalog, fixtures


def build(root, raw, destination):
    """Write a candidate release in a new directory. Leave published data intact."""
    catalog, fixtures = scan_raw(raw)
    catalog["resources"] = resource_lock(root)
    for name, task in catalog["tasks"].items():
        task["scene_sha256"] = file_hash(root / "src/dexjoco2/tasks" / name / "scene.usda")
    destination.mkdir(parents=True, exist_ok=False)
    # Keep timing arrays on a single line for easier review.
    rows = json.dumps(catalog, indent=2, sort_keys=True, allow_nan=False)
    for task in catalog["tasks"].values():
        ticks = task["human_ticks"]
        rows = rows.replace("[\n        " + ",\n        ".join(map(str, ticks)) + "\n      ]", json.dumps(ticks))
    (destination / "catalog.json").write_text(rows + "\n")
    with gzip.GzipFile(str(destination / "fixtures.json.gz"), "wb", mtime=0) as stream:
        stream.write(canonical(fixtures).encode())
    variants = parse((DATA / "instructions.json").read_bytes())
    for name, task in catalog["tasks"].items():
        task["variants"] = variants[name]
    (destination / "suite.sha256").write_text(digest([RULES, catalog]) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.root, args.raw, args.output)
