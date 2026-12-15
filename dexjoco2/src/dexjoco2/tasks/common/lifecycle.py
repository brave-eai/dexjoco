"""Shared lifecycle operations, composed by task-owned environment methods.

Special mechanisms still own their reset preparation, teardown order and recipe
validation. These helpers cover only the invariant runtime/sensor operations.
"""
from typing import Protocol

from dexjoco2.randomization.recipes import configure_layout
from dexjoco2.tasks.protocol import EpisodeTask, ResetResult


class ManagedTask(EpisodeTask, Protocol):
    _closed: bool


def reset_task(task: EpisodeTask) -> ResetResult:
    task.runtime.reset()
    task.sync()
    return task.observe(), task.info()


def close_task(task: ManagedTask) -> None:
    if task.tactile is not None:
        task.tactile.close()
    task._closed = True


def configure_task_layout(task: EpisodeTask, enabled: bool, seed: int = 0,
                          *, unsupported: str = 'Randomization requires a complete task scene') -> ResetResult | None:
    if configure_layout(task, enabled, seed):
        return None
    if enabled:
        raise ValueError(unsupported)
    return task.reset()
