"""Structural interface used by collection and replay; no Isaac imports.

Tasks implement this protocol without inheriting a shared environment. Mechanism
logic, state layout and reset reconstruction remain owned by each task.
Tasks with camera-dependent predicates may also implement
restore_replay_camera(metadata), called before replay configuration comparison.
Derived task geometry can declare replay_geometry_fields, restored by the common
geometry module before configuration comparison and episode-start reset.
"""
from collections.abc import Callable, Mapping, Sequence
from typing import Protocol, TypeAlias, runtime_checkable

from dexjoco2.simulation.protocol import TaskRuntime
from dexjoco2.sensors.protocol import TactileSensor

ResetResult: TypeAlias = tuple[dict, dict]


@runtime_checkable
class PlaybackStateTask(Protocol):
    """Optional task-owned articulation restoration before render synchronization."""

    def restore_playback_state(self, fields: Mapping, object_pose_paths: Sequence[str]) -> None:
        """Apply recorded joints/roots without stepping physics or task rules.

        object_pose_paths defines the order of fields['object_pose'].
        Missing required state must raise; never infer it from live task state.
        """
        ...


@runtime_checkable
class PlaybackVisualTask(Protocol):
    """Optional presentation of a recorded frame after object poses reach USD."""

    def update_playback_visuals(self, fields: Mapping) -> None:
        """Update appearance without replacing task state or advancing timers.

        May be called repeatedly for a frame or with non-monotonic frame order.
        """
        ...


class EpisodeState(Protocol):
    """Measurements advance through the recording tail; tasks may invalidate success on failure."""
    steps: int
    succeed: bool
    truncated: bool
    elapsed: float

    @property
    def done(self) -> bool: ...

    @property
    def status(self) -> str: ...


class EpisodeTask(Protocol):
    task_name: str

    @property
    def runtime(self) -> TaskRuntime: ...

    @property
    def state(self) -> EpisodeState: ...

    @property
    def tactile(self) -> TactileSensor | None:
        """None disables tactile observations in collection, replay and policy use."""
        ...

    def update(self, *, render: bool = False, before_step: Callable[[TaskRuntime], None] | None = None,
               timings: dict | None = None) -> dict:
        """Advance one physics tick and update mechanism/termination state."""
        ...

    def observe(self) -> dict:
        """Return named observations; state groups TCP, hand and initial task references."""
        ...

    def sync(self) -> None: ...
    def reset(self) -> ResetResult: ...
    def capture_reset_recipe(self) -> dict: ...
    def reset_from_recipe(self, recipe: Mapping) -> ResetResult: ...
    def collection_metadata(self) -> dict: ...
    def report_replay_metadata(self, metadata: Mapping) -> None:
        """Report config.REPLAY_DIFFERENCE_FIELDS differences without rejecting replay."""
        ...

    def collection_camera_path(self) -> str: ...
    def collection_status(self) -> str: ...
    def set_object_randomization(self, enabled: bool, seed: int = 0) -> ResetResult | None: ...
    def info(self) -> dict: ...
    def close(self) -> None: ...
