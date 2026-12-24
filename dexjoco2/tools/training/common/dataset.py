"""Read a policy-specific view of a complete bilateral LeRobot dataset."""

import copy
import math
from pathlib import Path
from typing import NamedTuple

import datasets
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from lerobot.datasets import dataset_metadata
from lerobot.datasets.dataset_reader import DatasetReader
from lerobot.datasets.feature_utils import check_delta_timestamps, get_delta_indices, get_hf_features_from_features
from lerobot.datasets.io_utils import hf_transform_to_torch
from lerobot.datasets.utils import delta_window

from .policy_contract import (
    TACMAP_ENCODING, TACTILE_PREFIXES, TACTILE_SHAPE, merged_sources, read_contract, rgb_streams_for, select_rgb,
    tactile_features, tactile_video_key,
    validate_gray_features, validate_tactile_features, validate_tactile_metadata,
)
from .tactile_frames import FLAT, HandFrames, sensor_values


def load_episode_index(root):
    """Project boundaries/video references at Parquet read time, before decompression."""
    paths = sorted((Path(root) / "meta/episodes").glob("*/*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No episode metadata under {root}")
    tables = []
    for path in paths:
        parquet = pq.ParquetFile(path)
        columns = [name for name in parquet.schema_arrow.names if not name.startswith("stats/")]
        tables.append(parquet.read(columns=columns).replace_schema_metadata(None))
    # Construct an in-memory HF table; Dataset.from_parquet would write an Arrow cache.
    return datasets.Dataset(pa.concat_tables(tables))


def shift_indices(table, **offsets):
    """Keep all payload columns in their original Arrow buffers."""
    for key, offset in offsets.items():
        field = table.schema.field(key)
        values = pc.add(table[key], pa.scalar(offset, type=field.type))
        table = table.set_column(table.schema.get_field_index(key), field, values)
    return table


def _append_shifted(table, **offsets):
    return pa.concat_tables([table, shift_indices(table, **offsets)])


class Source(NamedTuple):
    root: Path
    episode_offset: int = 0
    frame_offset: int = 0
    task_indices: tuple = ()

    def read(self, path, columns):
        table = pq.ParquetFile(path).read(columns=columns)
        if self.task_indices:
            table = shift_indices(table, episode_index=self.episode_offset, index=self.frame_offset)
            field = table.schema.field("task_index")
            tasks = pc.take(pa.array(self.task_indices, type=field.type), table["task_index"])
            table = table.set_column(table.schema.get_field_index("task_index"), field, tasks)
        return table


class ProjectedMetadata(dataset_metadata.LeRobotDatasetMetadata):
    """Load native metadata without decompressing per-episode tactile statistics."""

    def _load_metadata(self):
        self.rgb_views = [{}]
        self.info = dataset_metadata.load_info(self.root)
        self.source_episodes = self.total_episodes
        self.source_frames = self.total_frames
        dataset_metadata.check_version_compatibility(self.repo_id, self._version, dataset_metadata.CODEBASE_VERSION)
        self.tasks = dataset_metadata.load_tasks(self.root) if self.total_tasks else None
        self.episodes = load_episode_index(self.root) if self.total_episodes else None
        self.stats = dataset_metadata.load_stats(self.root)
        self.parts = self._episode_sources()

    def _episode_sources(self):
        """Map each episode to its source, including older self-contained datasets."""
        parts = []
        frames = 0
        if (self.root / "sources.json").is_file():
            for source in merged_sources(self.root).values():
                if "virtual" not in source:
                    continue
                index = source["virtual"]
                part = Source(Path(source["root"]), len(parts), frames, tuple(index["task_indices"]))
                parts.extend([part] * len(source["source_episodes"]))
                frames += index["frames"]
        if not parts:
            return [Source(Path())] * self.source_episodes
        if len(parts) != self.source_episodes or frames != self.source_frames:
            raise ValueError("Source counts differ from the merged index. Rerun dexjoco2-merge.")
        return parts

    def get_data_file_path(self, ep_index):
        return self.parts[ep_index % self.source_episodes].root / super().get_data_file_path(ep_index)

    def get_video_file_path(self, ep_index, vid_key):
        view, episode = divmod(ep_index, self.source_episodes)
        key = self.rgb_views[view].get(vid_key, vid_key)
        return self.parts[episode].root / super().get_video_file_path(ep_index, key)

    def expand_rgb(self, table):
        """Append randomized episodes using global offsets, even for a filtered split."""
        self.episodes = datasets.Dataset(_append_shifted(
            self.episodes.data.table, episode_index=self.source_episodes,
            dataset_from_index=self.source_frames, dataset_to_index=self.source_frames,
        ))
        self.info.total_episodes *= 2
        self.info.total_frames *= 2
        self.info.splits = {"train": f"0:{self.total_episodes}"}
        return _append_shifted(table, episode_index=self.source_episodes, index=self.source_frames)


def rgb_keys(contract, source):
    prefix = contract["rgb_streams"][source]
    return {f"observation.images.{name}": f"observation.images.{prefix}{name}" for name in contract["cameras"]}


class PolicyReader(DatasetReader):
    """Keep the shared RGB layout without decoding restricted wrist videos."""

    def __init__(self, *, masked_images, random_rgb, **kwargs):
        super().__init__(**kwargs)
        self.masked_images = masked_images
        self.random_rgb = random_rgb

    def _query_videos(self, query_timestamps, ep_idx):
        # Choose once per sample, before dispatching all cameras and their temporal windows.
        view_index, source_episode = divmod(ep_idx, self._meta.source_episodes)
        view = self._meta.rgb_views[torch.randint(2, ()).item() if self.random_rgb else view_index]
        masked = self.masked_images.get(source_episode, ())
        visible = {view[k]: times for k, times in query_timestamps.items() if k not in masked}
        decoded = super()._query_videos(visible, ep_idx)
        frames = {key: decoded[video] for key, video in view.items() if key not in masked}
        for key in masked:
            shape = self._meta.features[key]["shape"]
            dtype = torch.uint8 if self._return_uint8 else torch.float32
            frames[key] = torch.zeros((len(query_timestamps[key]), *shape), dtype=dtype).squeeze(0)
        return frames


class PolicyTrainingDataset(torch.utils.data.Dataset):
    """Select policy fields before the RGB reader can augment or decode tactile videos."""

    def __init__(
        self,
        repo_id,
        root,
        *,
        control_mode="bimanual",
        rgb_source=None,
        tactile_modalities=(),
        episodes=None,
        delta_timestamps=None,
        image_transforms=None,
        revision=None,
        video_backend=None,
        return_uint8=True,
        depth_output_unit="mm",
        tolerance_s=1e-4,
        repo_type="dataset",
        subfolder=None,
        video_decoder_cache_size=None,
        storage_options=None,
    ):
        """Initialize the view or worker resources, releasing partial resources on failure."""
        if subfolder is not None:
            raise ValueError("Set dataset.root to the local dataset directory and omit dataset.subfolder")
        self.root = Path(root).resolve()
        self.repo_id = repo_id
        if repo_type != "dataset" or video_decoder_cache_size is not None or storage_options:
            raise ValueError("This adapter reads a local parquet/mp4 dataset only")
        contract = read_contract(self.root, control_mode)
        self.rgb_source = select_rgb(contract["rgb_streams"], rgb_source)
        views = [rgb_keys(contract, source) for source in rgb_streams_for(self.rgb_source)]
        self.meta = ProjectedMetadata(repo_id, root=self.root, revision=revision)
        self.masked_images = {}
        self.inactive_left = set()
        if contract.get("inactive_left"):
            self.inactive_left.update(range(self.meta.total_episodes))
            keys = tuple(f"observation.images.{camera}" for camera in contract["masked_cameras"])
            self.masked_images = dict.fromkeys(self.inactive_left, keys)
        for start, end, _ in contract.get("inactive_left_ranges", ()):
            self.inactive_left.update(range(start, end))
        for start, end, instruction, masked in contract.get("camera_mask_ranges", ()):
            tasks = self.meta.episodes[start:end]["tasks"]
            if len(tasks) != end - start or any(task != [instruction] for task in tasks):
                raise ValueError("Camera mask provenance differs from merged episode metadata")
            keys = tuple(f"observation.images.{camera}" for camera in masked)
            self.masked_images.update(dict.fromkeys(range(start, end), keys))
        indices = contract["indices"]
        sensors = tactile_features(contract["sides"], tactile_modalities)
        validate_tactile_metadata(contract["tactile"], tactile_modalities)
        depth_keys = [key for key in sensors if key.startswith(TACTILE_PREFIXES[0])]
        wrench = {key: shape for key, shape in sensors.items() if key.startswith(TACTILE_PREFIXES[1])}
        validate_tactile_features(self.meta.features, wrench)
        gray = bool(depth_keys) and contract["tactile"].get("encoding") == TACMAP_ENCODING
        if gray:
            validate_gray_features(self.meta.features, depth_keys, self.meta.fps)
            from .tactile_video import VideoHandFrames
            selected = episodes if episodes is not None else range(self.meta.total_episodes)
            self.tactile_frames = [VideoHandFrames(self.meta, side, selected) for side in contract["sides"]]
        elif FLAT not in self.meta.features:
            validate_tactile_features(self.meta.features, {key: sensors[key] for key in depth_keys})
        columns = [
            "observation.state",
            "action",
            "timestamp",
            "frame_index",
            "episode_index",
            "index",
            "task_index",
        ]
        columns.extend(wrench)
        cameras = list(views[0])
        video_keys = {key for view in views for key in view.values()}
        keep = set(columns + cameras)
        features = {k: copy.deepcopy(v) for k, v in self.meta.features.items() if k in columns}
        stats = {k: v for k, v in self.meta.stats.items() if k in columns or k in sensors}
        self.meta.rgb_views = views
        for key in cameras:
            features[key] = copy.deepcopy(self.meta.features[views[0][key]])
            available = [self.meta.stats[v[key]] for v in views if v[key] in self.meta.stats]
            if len(available) == 2:
                from lerobot.datasets.compute_stats import aggregate_feature_stats

                stats[key] = aggregate_feature_stats(available)
            elif available:
                stats[key] = available[0]
        depth_features = {key: copy.deepcopy(self.meta.features.get(
            key, {"dtype": "float32", "shape": sensors[key], "names": None}
        )) for key in depth_keys}
        for key, idx in indices.items():
            source_dim = features[key]["shape"][0]
            features[key]["shape"] = (len(idx),)
            if features[key].get("names"):
                features[key]["names"] = [features[key]["names"][i] for i in idx]
            selected_stats = {}
            for stat, value in stats[key].items():
                array = np.asarray(value)
                if stat != "count" and array.shape != (source_dim,):
                    raise ValueError(f"Invalid normalization shape: {key}/{stat}")
                selected_stats[stat] = array.copy() if stat == "count" else array[idx].copy()
            stats[key] = selected_stats
        self.meta.info.features = features
        self.meta.stats = stats
        # Reader and samplers only need episode boundaries and selected video offsets.
        # Drop unused per-episode tactile statistics from this in-memory view.
        episode_columns = [
            k
            for k in self.meta.episodes.column_names
            if not k.startswith("stats/") and (not k.startswith("videos/") or k.split("/")[1] in video_keys)
        ]
        self.meta.episodes = self.meta.episodes.select_columns(episode_columns)
        self.image_transforms = image_transforms
        depth_times = {key: delta_timestamps[key] for key in depth_keys if key in (delta_timestamps or {})}
        if delta_timestamps is not None:
            delta_timestamps = {k.replace("observation.images.randomized_", "observation.images."): v
                                for k, v in delta_timestamps.items()}
            delta_timestamps = {k: v for k, v in delta_timestamps.items() if k in keep}
        self.reader = PolicyReader(
            masked_images=self.masked_images,
            random_rgb=self.rgb_source == "both",
            meta=self.meta,
            root=self.root,
            episodes=episodes,
            tolerance_s=tolerance_s,
            video_backend=video_backend or "pyav",
            delta_timestamps=delta_timestamps,
            image_transforms=image_transforms,
            return_uint8=return_uint8,
            depth_output_unit=depth_output_unit,
        )
        episodes = self.reader.episodes
        selected_episodes = episodes if episodes is not None else range(self.meta.total_episodes)
        if not selected_episodes:
            raise ValueError("No episodes selected")
        # Preserve global episode order even when source paths sort differently.
        paths = {self.root / self.meta.get_data_file_path(i): self.meta.parts[i] for i in sorted(selected_episodes)}
        tables = []
        for path, part in paths.items():
            # Only the small fields belong in RAM. Read tactile frames on demand.
            table = part.read(path, columns)
            if episodes is not None:
                table = table.filter(pc.is_in(table["episode_index"], value_set=pa.array(selected_episodes)))
            for key, shape in wrench.items():
                if any(not np.isfinite(sensor_values(chunk, shape)).all() for chunk in table[key].chunks):
                    raise ValueError(f"Non-finite finger wrench in {path}: {key}")
            tables.append(project_table(table, indices))
        table = pa.concat_tables(tables)
        validate_rows(table, self.meta.episodes, selected_episodes)
        if self.rgb_source == "full":
            table = self.meta.expand_rgb(table)
            if episodes is not None:
                self.reader.episodes = episodes + [i + self.meta.source_episodes for i in episodes]
        self.episodes = self.reader.episodes
        self.reader.hf_dataset = datasets.Dataset(
            table,
            info=datasets.DatasetInfo(features=get_hf_features_from_features(features)),
        )
        self.reader.hf_dataset.set_transform(hf_transform_to_torch)
        self.reader._build_index_mapping()
        if not self.reader._check_cached_episodes_sufficient():
            raise ValueError("Missing selected episode rows or video files")
        if self.rgb_source == "both":
            for i in selected_episodes:
                for key in views[1].values():
                    path = self.root / self.meta.get_video_file_path(i, key)
                    if not path.is_file():
                        raise FileNotFoundError(path)
        self.depth_by_source = {}
        if not gray:
            self.tactile_frames = []
            if depth_keys:
                # Legacy float maps keep their per-task cache and local frame numbering.
                for part in set(paths.values()):
                    self.depth_by_source[part.frame_offset] = [
                        HandFrames(self.root / part.root, side) for side in contract["sides"]
                    ]
        check_delta_timestamps(depth_times, self.meta.fps, tolerance_s)
        self.depth_indices = get_delta_indices(depth_times, self.meta.fps)
        self.meta.info.features.update(depth_features)
        dim = contract["dim"]
        print(
            f"POLICY_DATA control_mode={control_mode} selected_sides={','.join(contract['sides'])} "
            f"state_dim={dim} action_dim={dim} rgb_source={self.rgb_source} cameras={cameras} "
            f"frames={len(self)} source={self.root} storage=in_memory_view",
            flush=True,
        )

    @property
    def hf_dataset(self):
        """Expose the projected Hugging Face table for official samplers."""
        return self.reader.hf_dataset

    @property
    def num_frames(self):
        """Return the selected frame count from the official reader."""
        return self.reader.num_frames

    @property
    def num_episodes(self):
        """Return the selected episode count."""
        return self.reader.num_episodes

    @property
    def features(self):
        """Expose the projected feature metadata."""
        return self.meta.features

    @property
    def fps(self):
        """Return the dataset control frequency."""
        return self.meta.fps

    @property
    def absolute_to_relative_idx(self):
        """Expose the episode-aware row mapping used by native samplers."""
        return self.reader.absolute_to_relative_idx

    def __len__(self):
        """Return the number of selected frames."""
        return self.num_frames

    def _policy_sample(self, item):
        # Both RGB renderings share physical arm masks and tactile storage.
        episode_index = int(item["episode_index"]) % self.meta.source_episodes
        inactive = episode_index in self.inactive_left
        if self.inactive_left:
            item["left_arm_is_pad"] = torch.tensor(inactive)
        # Augmentation can turn a black placeholder into a nonzero image.
        if self.image_transforms is not None:
            for key in self.masked_images.get(episode_index, ()):
                item[key] = torch.zeros_like(item[key])
        if not self.tactile_frames and not self.depth_by_source:
            return item
        absolute = int(item["index"]) % self.meta.source_frames
        episode = self.meta.episodes[episode_index]
        start, end = episode["dataset_from_index"], episode["dataset_to_index"]
        offset = self.meta.parts[episode_index].frame_offset if self.depth_by_source else 0
        for frames in self.depth_by_source.get(offset, self.tactile_frames):
            loaded = {}
            skip = inactive and frames.keys[0].startswith("observation.tactile.left.")
            for finger, key in enumerate(frames.keys):
                deltas = self.depth_indices.get(key)
                if deltas is None:
                    positions = [absolute]
                else:
                    positions, item[f"{key}_is_pad"] = delta_window(absolute, deltas, start, end)
                if skip:
                    shape = TACTILE_SHAPE if deltas is None else (len(positions), *TACTILE_SHAPE)
                    item[key] = torch.zeros(shape, dtype=torch.float32)
                    continue
                for position in positions:
                    if position not in loaded:
                        loaded[position] = frames.read(position - offset)
                values = [torch.from_numpy(loaded[position][finger]) for position in positions]
                item[key] = values[0] if deltas is None else torch.stack(values)
        return item

    def __getitem__(self, index):
        """Read one sample through the official reader and its configured time windows."""
        return self._policy_sample(self.reader.get_item(index))

    def __getitems__(self, indices):
        """Read a batch through the official reader."""
        return [self._policy_sample(item) for item in self.reader.get_items(indices)]


def project_table(table, indices):
    """Project low-dimensional Arrow columns while preserving float32 values."""
    for key, idx in indices.items():
        values = np.asarray(table[key].to_pylist(), dtype=np.float32)
        if values.ndim != 2 or not np.isfinite(values).all():
            raise ValueError(f"Invalid numerical data: {key}")
        selected = np.ascontiguousarray(values[:, idx])
        array = pa.FixedSizeListArray.from_arrays(pa.array(selected.reshape(-1)), len(idx))
        table = table.set_column(table.schema.get_field_index(key), key, array)
    return table.replace_schema_metadata(None)


def validate_rows(table, episodes, selected):
    cursor = 0
    for episode_index in sorted(selected):
        episode = episodes[episode_index]
        start, end = episode["dataset_from_index"], episode["dataset_to_index"]
        count = end - start
        rows = table.slice(cursor, count)
        if (count < 1 or not np.array_equal(rows["index"].to_numpy(), np.arange(start, end))
                or not np.array_equal(rows["frame_index"].to_numpy(), np.arange(count))
                or not np.all(rows["episode_index"].to_numpy() == episode_index)):
            raise ValueError(f"Frame alignment differs from metadata for episode {episode_index}")
        cursor += count
    if cursor != len(table):
        raise ValueError("Unexpected rows outside the selected episodes")


def validate_policy_features(policy, contract, modalities, rename_map):
    cameras = {f"observation.images.{name}": tuple(shape) for name, shape in contract["image_shapes"].items()}
    if set(rename_map).difference(cameras):
        raise ValueError("Only selected camera keys may be renamed")
    available = {"observation.state": (contract["dim"],)}
    available.update({rename_map.get(key, key): shape for key, shape in cameras.items()})
    if len(available) != 1 + len(cameras) or any(key.startswith(TACTILE_PREFIXES) for key in available):
        raise ValueError("rename_map collides with another observation field")
    sensors = tactile_features(contract["sides"], modalities)
    if policy.input_features:
        actual = {key: tuple(value.shape) for key, value in policy.input_features.items()}
        actual_sensors = {key: shape for key, shape in actual.items() if key.startswith(TACTILE_PREFIXES)}
        if policy.type == "pi05_deform" and actual_sensors != sensors:
            raise ValueError("PI05 deform inputs must match all selected finger maps")
        if policy.type == "pi05_wrench" and actual_sensors != sensors:
            raise ValueError("PI05 wrench inputs must match all selected finger wrench fields")
        if {key: shape for key, shape in actual.items() if key not in actual_sensors} != available or any(
            sensors.get(key) != shape for key, shape in actual_sensors.items()
        ):
            raise ValueError(f"Policy inputs mismatch: expected {available} and declared sensors {sensors}, got {actual}")
    if policy.output_features and {key: tuple(value.shape) for key, value in policy.output_features.items()} != {
        "action": (contract["dim"],)
    }:
        raise ValueError(f"Policy must output {contract['dim']}D actions")


def split_episodes(meta, selected, fraction):
    """Hold out the last ceil(n * fraction) episodes per task, as in LeRobot 0.7.1."""
    if not fraction:
        return selected, None
    tasks = meta.episodes["tasks"]
    groups = {}
    candidates = range(meta.total_episodes) if selected is None else selected
    for index in candidates:
        task = tasks[index][0] if tasks[index] else ""
        groups.setdefault(task, []).append(index)
    train, validation = [], []
    for indices in groups.values():
        end = len(indices) - math.ceil(len(indices) * fraction)
        train.extend(indices[:end])
        validation.extend(indices[end:])
    if not train:
        raise ValueError(f"eval_split={fraction} leaves 0 training episodes")
    return train, validation


def make_datasets(cfg, *, contract, modalities, rgb_source=None):
    """Build projected views after splitting the episode index, before reading frames."""
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.utils import resolve_episode_indices
    from lerobot.transforms import ImageTransforms
    from lerobot.utils.constants import IMAGENET_STATS

    data = cfg.dataset
    if data.streaming or not data.root or not isinstance(data.repo_id, str):
        raise ValueError("Training requires one local dataset.root and streaming=false")
    validate_policy_features(cfg.policy, contract, modalities, cfg.rename_map or {})
    meta = ProjectedMetadata(data.repo_id, root=data.root, revision=data.revision)
    selected = resolve_episode_indices(data.episodes, meta.total_episodes, data.exclude_episodes)
    training, held_out = split_episodes(meta, selected, data.eval_split)
    deltas = resolve_delta_timestamps(cfg.trainable_config, meta, cfg.rename_map)
    if deltas and contract["tactile"].get("encoding") == TACMAP_ENCODING:
        for key in tactile_features(contract["sides"], modalities):
            if key.startswith(TACTILE_PREFIXES[0]) and tactile_video_key(key) in deltas:
                deltas[key] = deltas.pop(tactile_video_key(key))
    images = data.image_transforms

    def view(episodes, transforms=None, source=rgb_source):
        dataset = PolicyTrainingDataset(
            data.repo_id, data.root, control_mode=contract["control_mode"], tactile_modalities=modalities, rgb_source=source,
            episodes=episodes, delta_timestamps=deltas, image_transforms=transforms, revision=data.revision,
            video_backend=data.video_backend, depth_output_unit=data.depth_output_unit, tolerance_s=cfg.tolerance_s,
            repo_type=data.repo_type, video_decoder_cache_size=data.video_decoder_cache_size,
            storage_options=data.storage_options, subfolder=getattr(data, "subfolder", None),
        )
        if data.use_imagenet_stats:
            for key in dataset.meta.camera_keys:
                if key not in dataset.meta.depth_keys:
                    stats = dataset.meta.stats.setdefault(key, {})
                    stats.update({k: torch.tensor(v, dtype=torch.float32) for k, v in IMAGENET_STATS.items()})
        return dataset

    transforms = ImageTransforms(images) if images.enable and images.backend == "dataloader" else None
    train = view(training, transforms)
    # Keep held-out metrics repeatable when training with stochastic RGB selection.
    validation_source = "standard" if rgb_source == "both" else rgb_source
    validation = view(held_out, source=validation_source) if held_out is not None else None
    if cfg.policy.type == "pi05_wrench":
        from tools.training.policies.pi05_wrench import set_training_stats

        set_training_stats(train, validation, contract["sides"])
    return train, validation
