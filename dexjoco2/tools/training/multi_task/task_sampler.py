"""Balance task exposure while retaining LeRobot's episode and resume semantics."""
import logging
import math
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from lerobot.datasets.sampler import EpisodeAwareSampler


class TaskBalancedSampler(EpisodeAwareSampler):
    def __init__(self, *args, task_indices, global_batch_size, **kwargs):
        super().__init__(*args, **kwargs)
        frames = np.asarray(self.indices, dtype=np.int64)
        tasks = task_indices[frames]
        task_ids = np.unique(tasks)
        self.task_frames = [torch.from_numpy(frames[tasks == task]) for task in task_ids]
        counts = [len(pool) for pool in self.task_frames]
        if not counts:
            raise ValueError("No task frames remain after applying the episode window")
        # Align to complete task rounds and global batches so DDP adds no padding.
        quota_unit = global_batch_size // math.gcd(global_batch_size, len(task_ids))
        self.frames_per_task = math.ceil(max(counts) / quota_unit) * quota_unit
        logging.info("Task-balanced sampling: eligible frames by task_index=%s, epoch quota=%d per task",
                     dict(zip(task_ids.tolist(), counts, strict=True)), self.frames_per_task)

    def __len__(self):
        return self.frames_per_task * len(self.task_frames)

    def _iter_epoch(self, epoch, start):
        generator = self._epoch_generator(epoch)
        columns = []
        for frames in self.task_frames:
            # Exhaust a shuffled pool before drawing from it again.
            repeats = math.ceil(self.frames_per_task / len(frames))
            column = torch.cat([frames[torch.randperm(len(frames), generator=generator)] for _ in range(repeats)])
            columns.append(column[:self.frames_per_task])
        rounds = torch.stack(columns, dim=1)
        task_order = torch.rand(rounds.shape, generator=generator).argsort(dim=1)
        return iter(rounds.gather(1, task_order).flatten()[start:].tolist())


@contextmanager
def task_sampling(requested):
    """Preserve the task quota and native resume offsets."""
    from lerobot.scripts import lerobot_train
    from lerobot.utils.constants import TRAINING_STATE_DIR

    make_dataloaders = lerobot_train.make_dataloaders
    native_sampler = lerobot_train.EpisodeAwareSampler
    save_checkpoint = lerobot_train.save_checkpoint
    sampling_file = Path(TRAINING_STATE_DIR) / "task_sampling.txt"
    sampling = requested or "balanced"

    def dataloaders(cfg, dataset, eval_dataset, step, parallel_dims):
        nonlocal sampling
        if cfg.resume:
            sampling = (cfg.checkpoint_path / sampling_file).read_text().strip()
            if sampling not in ("frame", "balanced") or (requested and requested != sampling):
                raise ValueError(f"Cannot change the checkpoint task sampling mode {sampling!r}")
        if sampling == "frame":
            return make_dataloaders(cfg, dataset, eval_dataset, step, parallel_dims)
        tasks = dataset.hf_dataset.data.column("task_index").to_numpy()
        global_batch = cfg.batch_size * parallel_dims.dp_world_size
        if cfg.resume and step:
            metadata = lerobot_train.load_training_metadata(cfg.checkpoint_path / TRAINING_STATE_DIR)
            saved_global_batch = metadata["batch_size"] * metadata["dp_world_size"]
            if saved_global_batch != global_batch:
                raise ValueError("Task-balanced resume requires the original global batch size")

        def sampler(*args, **kwargs):
            if kwargs.get("shuffle"):
                return TaskBalancedSampler(*args, task_indices=tasks, global_batch_size=global_batch, **kwargs)
            return native_sampler(*args, **kwargs)

        with patch.object(lerobot_train, "EpisodeAwareSampler", sampler):
            return make_dataloaders(cfg, dataset, eval_dataset, step, parallel_dims)

    def save(**kwargs):
        save_checkpoint(**kwargs)
        if lerobot_train.is_main_process():
            (kwargs["checkpoint_dir"] / sampling_file).write_text(sampling + "\n")

    with (
        patch.object(lerobot_train, "make_dataloaders", dataloaders),
        patch.object(lerobot_train, "save_checkpoint", save),
    ):
        yield
