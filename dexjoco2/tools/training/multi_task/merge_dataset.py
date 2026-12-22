"""Index multiple LeRobot tasks for training directly from the source datasets."""

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from lerobot.datasets import aggregate, dataset_metadata

from tools.training.common.dataset import ProjectedMetadata, shift_indices, validate_rows
from tools.training.common.policy_contract import (
    TACMAP_ENCODING, TACTILE_MODALITIES, read_contract, source_metadata_digest, tactile_features, tactile_keys,
    validate_gray_features, validate_tactile_features, validate_tactile_metadata,
)


def validate_files(src):
    """Check source references and frame boundaries without decoding the videos."""
    episodes = src.episodes
    for key in src.video_keys:
        prefix = f"videos/{key}"
        files = set(zip(episodes[f"{prefix}/chunk_index"], episodes[f"{prefix}/file_index"], strict=True))
        for chunk, file in files:
            path = src.root / src.video_path.format(video_key=key, chunk_index=chunk, file_index=file)
            if not path.is_file():
                raise FileNotFoundError(path)
    files = set(zip(episodes["data/chunk_index"], episodes["data/file_index"], strict=True))
    columns = ["index", "episode_index", "frame_index"]
    rows = []
    for chunk, file in sorted(files):
        path = src.root / src.data_path.format(chunk_index=chunk, file_index=file)
        parquet = pq.ParquetFile(path)
        missing = set(src.features).difference(src.video_keys, parquet.schema_arrow.names)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        rows.append(parquet.read(columns=columns).replace_schema_metadata(None))
    table = pa.concat_tables(rows)
    if len(table) != src.total_frames:
        raise ValueError(f"{src.root}: frame count differs from metadata")
    validate_rows(table, episodes, range(src.total_episodes))


def write_index(metadata, sources, output, destination):
    fps, robot, _ = aggregate.validate_all_metadata(metadata)
    features = aggregate.merge_video_feature_info_for_aggregate(metadata)
    dst = dataset_metadata.LeRobotDatasetMetadata.create(
        repo_id=destination.name, root=output, fps=fps, robot_type=robot, features=features, use_videos=True,
    )
    tasks = pd.concat([source.tasks for source in metadata]).index.unique()
    dst.tasks = pd.DataFrame({"task_index": range(len(tasks))}, index=pd.Index(tasks, name="task"))
    tables = []
    episode_offset = frame_offset = 0
    for src, contract in zip(metadata, sources.values(), strict=True):
        if (src.data_path, src.video_path) != (dst.data_path, dst.video_path):
            raise ValueError(f"{src.root}: incompatible LeRobot file paths")
        if len(contract["source_episodes"]) != src.total_episodes:
            raise ValueError(f"{src.root}: episode count differs from provenance")
        validate_files(src)
        # Shard numbers and video timestamps stay local to the original task.
        tables.append(shift_indices(src.episodes.data.table, episode_index=episode_offset,
                                    dataset_from_index=frame_offset, dataset_to_index=frame_offset))
        contract["root"] = os.path.relpath(src.root, destination)
        contract["virtual"] = {
            "frames": src.total_frames,
            "metadata_sha256": source_metadata_digest(src.root),
            "task_indices": dst.tasks.loc[src.tasks.index, "task_index"].tolist(),
        }
        fixture = Path(contract["source_episodes"][0])
        if fixture.parent == src.root / "reset":
            contract["source_episodes"][0] = str(fixture.relative_to(src.root))
        episode_offset += src.total_episodes
        frame_offset += src.total_frames

    index = output / aggregate.DEFAULT_EPISODES_PATH.format(chunk_index=0, file_index=0)
    index.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.concat_tables(tables), index, compression="zstd")
    aggregate.finalize_aggregation(dst, metadata)
    (output / "sources.json").write_text(json.dumps(sources, indent=2) + "\n")


def merge(datasets, output):
    out = Path(output).resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sources = {}
    metadata = []
    roots = [Path(root).resolve() for root in datasets]
    sensors = tactile_features(("right", "left"), TACTILE_MODALITIES)
    wrenches = tactile_features(("right", "left"), ("finger_wrench",))
    for root in roots:
        contract = read_contract(root, "bimanual")
        name = contract["task"]
        if not name or name in sources:
            raise ValueError(f"{root}: expected a distinct single-task dataset")
        if sources and contract["state_layout"] != next(iter(sources.values()))["state_layout"]:
            raise ValueError("Source state layouts differ")
        if sources and contract["rgb_streams"] != next(iter(sources.values()))["rgb_streams"]:
            raise ValueError("Install matching standard and/or randomized RGB streams for every task before merging")
        touch = contract["tactile"]
        if sources and touch != next(iter(sources.values()))["tactile"]:
            raise ValueError("Cannot merge different tactile representations")
        info = json.loads((root / "meta/info.json").read_text())
        if touch.get("encoding") == TACMAP_ENCODING:
            validate_tactile_metadata(touch, TACTILE_MODALITIES)
            validate_gray_features(info["features"], tactile_keys(contract["sides"]), info["fps"])
            validate_tactile_features(info["features"], wrenches)
        elif touch.get("depth_unit") is None:
            validate_tactile_metadata(touch, ("finger_wrench",))
            validate_tactile_features(info["features"], wrenches)
        else:
            validate_tactile_metadata(touch, TACTILE_MODALITIES)
            validate_tactile_features(info["features"], sensors)
        meta = ProjectedMetadata(name, root=root)
        # Mixing old and new datasets must not yield depth statistics for only some tasks.
        meta.stats = {k: v for k, v in (meta.stats or {}).items() if not k.startswith("observation.tactile.")}
        for key, shape in wrenches.items():
            values = meta.stats.get(key, {})
            if (not {"mean", "std", "min", "max", "count"} <= values.keys()
                    or any(np.shape(value) != ((1,) if stat == "count" else shape) for stat, value in values.items())):
                raise ValueError(f"{root}: missing or invalid statistics for {key}")
        sources[name] = contract
        metadata.append(meta)

    with tempfile.TemporaryDirectory(prefix=".merge-", dir=out.parent) as tmp:
        merged = Path(tmp) / "dataset"
        write_index(metadata, sources, merged, out)
        merged.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True,
                        help="New index directory. Keep the source datasets available.")
    args = parser.parse_args()
    merge(args.datasets, args.output)


if __name__ == "__main__":
    main()
