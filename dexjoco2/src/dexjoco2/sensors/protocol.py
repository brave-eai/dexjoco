"""Task-facing tactile capabilities without loading a sensor backend."""
from collections.abc import Mapping, Sequence
from typing import Any, Protocol, TypeAlias, TypedDict
import numpy as np


# Native PhysX headers, contact points and friction anchors stay backend-owned.
ContactReport: TypeAlias = tuple[Sequence[Any], Sequence[Any], Sequence[Any]]


class TactileObservation(TypedDict):
    tactile: np.ndarray
    finger_wrench: np.ndarray
    haptic_force: np.ndarray
    contact_report_fresh: np.ndarray
    tactile_sim_time: float
    contact_sim_time: float


class TactileSummary(TypedDict):
    max_depth_mm: np.ndarray
    normal_force_n: np.ndarray
    contact_report_fresh: np.ndarray


class TactileSensor(Protocol):
    """Capabilities of an enabled sensor; disabled tasks expose tactile=None."""

    @property
    def metadata(self) -> Mapping[str, object]: ...

    def sync(self) -> None: ...
    def update(self, report: ContactReport | None = None) -> None: ...
    def read(self) -> TactileObservation: ...
    def summary(self) -> TactileSummary: ...
    def feedback_forces(self) -> np.ndarray: ...
    def close(self) -> None: ...
