"""Merge LeRobot datasets while preserving bilateral depth maps and fingertip wrenches."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from lerobot.datasets import aggregate, dataset_metadata
from lerobot.datasets.utils import update_chunk_file_indices

from tools.training.common.dataset import ProjectedMetadata
from tools.training.common.policy_contract import (
    TACMAP_ENCODING, TACTILE_MODALITIES, read_contract, tactile_features, tactile_keys,
    validate_gray_features, validate_tactile_features, validate_tactile_metadata,
)
from tools.training.common.tactile_frames import sensor_values


def next_shard(root, path_template, indices, chunk_size):
    chunk, file = indices["chunk"], indices["file"]
    path = root / path_template.format(chunk_index=chunk, file_index=file)
    if path.exists():
        chunk, file = update_chunk_file_indices(chunk, file, chunk_size)
        path = root / path_template.format(chunk_index=chunk, file_index=file)
    indices.update(chunk=chunk, file=file)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path, (chunk, file)


def merge_data(src, dst, indices):
    """Keep each source shard separate while updating global row and task indices."""
    chunk_size = dst.info.chunks_size
    mapping = {}
    modalities = TACTILE_MODALITIES if "observation.tactile.right.thumb" in src.features else ("finger_wrench",)
    sensors = tactile_features(("right", "left"), modalities)
    episodes = src.episodes
    files = set(zip(episodes["data/chunk_index"], episodes["data/file_index"], strict=True))
    observation_tasks = pa.array(dst.tasks.loc[src.tasks.index, "task_index"], type=pa.int64())
    begins = np.asarray(episodes["dataset_from_index"])
    ends = np.asarray(episodes["dataset_to_index"])
    rows = 0
    for chunk, file in sorted(files):
        path = src.root / aggregate.DEFAULT_DATA_PATH.format(chunk_index=chunk, file_index=file)
        target, mapping[(chunk, file)] = next_shard(dst.root, aggregate.DEFAULT_DATA_PATH, indices, chunk_size)
        parquet = pq.ParquetFile(path)
        if set(sensors).difference(parquet.schema_arrow.names):
            raise ValueError(f"{path}: missing tactile columns")
        with pq.ParquetWriter(target, parquet.schema_arrow, compression="zstd", compression_level=3) as writer:
            for batch in parquet.iter_batches(batch_size=16, use_threads=False):
                indices_in_batch = batch.column("index").to_numpy()
                episode_indices = batch.column("episode_index").to_numpy()
                if (not np.array_equal(indices_in_batch, np.arange(rows, rows + len(batch)))
                        or np.any((episode_indices < 0) | (episode_indices >= len(begins)))
                        or np.any(indices_in_batch >= ends[episode_indices])
                        or not np.array_equal(batch.column("frame_index").to_numpy(),
                                              indices_in_batch - begins[episode_indices])):
                    raise ValueError(f"{path}: frame and episode indices disagree with source metadata")
                rows += len(batch)
                for key, shape in sensors.items():
                    values = sensor_values(batch.column(key), shape)
                    if not np.isfinite(values).all():
                        raise ValueError(f"{path}: non-finite values in {key}")
                replacements = {
                    "episode_index": pc.add(batch.column("episode_index"), dst.info.total_episodes),
                    "index": pc.add(batch.column("index"), dst.info.total_frames),
                    "task_index": pc.take(observation_tasks, batch.column("task_index")),
                }
                for key, column in replacements.items():
                    field = batch.schema.field(key)
                    batch = batch.set_column(batch.schema.get_field_index(key), field, column.cast(field.type))
                writer.write_batch(batch)
    if rows != src.total_frames:
        raise ValueError(f"{src.root}: frame count differs from metadata")
    indices["src_to_dst"] = mapping
    return indices


def merge_episode_metadata(src, dst, indices, data_idx, videos_idx):
    template = aggregate.DEFAULT_EPISODES_PATH
    episodes = src.episodes
    files = set(zip(episodes["meta/episodes/chunk_index"], episodes["meta/episodes/file_index"], strict=True))
    for chunk, file in sorted(files):
        parquet = pq.ParquetFile(src.root / template.format(chunk_index=chunk, file_index=file))
        target, (new_chunk, new_file) = next_shard(dst.root, template, indices, dst.info.chunks_size)
        columns = [
            key for key in parquet.schema_arrow.names
            if key.startswith(("meta/episodes/", "data/", "videos/", "stats/index/",
                               "stats/episode_index/", "stats/task_index/"))
            or key in ("tasks", "episode_index", "dataset_from_index", "dataset_to_index")
        ]
        # Older conversions included per-pixel statistics. Keep the same schema for every shard.
        schema = pa.schema([f for f in parquet.schema_arrow if not f.name.startswith("stats/observation.tactile.")])
        with pq.ParquetWriter(target, schema, compression="zstd", compression_level=3) as writer:
            for batch in parquet.iter_batches(batch_size=16, columns=schema.names, use_threads=False):
                small = batch.select(columns).to_pandas(ignore_metadata=True)
                updated = aggregate.update_meta_data(small, dst, indices, data_idx, videos_idx)
                updated["meta/episodes/chunk_index"] = new_chunk
                updated["meta/episodes/file_index"] = new_file
                for key in updated.columns:
                    field = batch.schema.field(key)
                    column = pa.array(updated[key], type=field.type)
                    batch = batch.set_column(batch.schema.get_field_index(key), field, column)
                writer.write_batch(batch)
    for video in videos_idx.values():
        video["latest_duration"] += video["episode_duration"]
    return indices


def merge_shards(sources, repo_id, output):
    """Use native video handling and final statistics with streaming tactile copies."""
    fps, robot, _ = aggregate.validate_all_metadata(sources)
    features = aggregate.merge_video_feature_info_for_aggregate(sources)
    cameras = [key for key, feature in features.items() if feature["dtype"] == "video"]
    dst = dataset_metadata.LeRobotDatasetMetadata.create(
        repo_id=repo_id, root=output, fps=fps, robot_type=robot, features=features, use_videos=bool(cameras),
    )
    tasks = pd.concat([source.tasks for source in sources]).index.unique()
    dst.tasks = pd.DataFrame({"task_index": range(len(tasks))}, index=pd.Index(tasks, name="task"))
    dst.episodes = {}
    data, episodes = dict(chunk=0, file=0), dict(chunk=0, file=0)
    videos = {key: dict(chunk=0, file=0, latest_duration=0, episode_duration=0) for key in cameras}
    for source in sources:
        videos = aggregate.aggregate_videos(
            source, dst, videos, dst.info.video_files_size_in_mb, dst.info.chunks_size, concatenate_videos=False,
        )
        merge_data(source, dst, data)
        merge_episode_metadata(source, dst, episodes, data, videos)
        dst.info.total_episodes += source.total_episodes
        dst.info.total_frames += source.total_frames
    aggregate.finalize_aggregation(dst, sources)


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
        merge_shards(metadata, out.name, merged)
        for name, contract in sources.items():
            fixture = Path(contract["source_episodes"][0])
            if fixture.parent == Path(contract["root"]) / "reset":
                target = Path("reset") / name / fixture.name
                shutil.copytree(fixture, merged / target)
                contract["source_episodes"][0] = str(target)
                contract["root"] = "."
        (merged / "sources.json").write_text(json.dumps(sources, indent=2) + "\n")
        merged.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    merge(args.datasets, args.output)


if __name__ == "__main__":
    main()
