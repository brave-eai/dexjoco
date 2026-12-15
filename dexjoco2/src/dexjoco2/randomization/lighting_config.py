"""Explicit indoor light groups; exterior and task-state emitters are excluded."""
from dataclasses import dataclass


@dataclass(frozen=True)
class LightTarget:
    path: str
    # Shader attribute paths belonging only to this fixture, never screens/indicators.
    emissions: tuple[str, ...] = ()
    fixture: str | None = None


@dataclass(frozen=True)
class LightingGroup:
    name: str
    role: str  # ceiling, auxiliary, or strip
    lights: tuple[LightTarget, ...]


@dataclass(frozen=True)
class LightingPolicy:
    groups: tuple[LightingGroup, ...]
    intensity_limits: tuple[float, float] = (.6, 1.6)

    def __post_init__(self):
        names = [group.name for group in self.groups]
        paths = [light.path for group in self.groups for light in group.lights]
        emissions = [path for group in self.groups for light in group.lights for path in light.emissions]
        if (not names or len(set(names)) != len(names) or any(not name for name in names)
                or any(group.role not in ('ceiling', 'auxiliary', 'strip') or not group.lights
                       for group in self.groups)
                or len(set(paths)) != len(paths) or len(set(emissions)) != len(emissions)
                or any(not path.startswith('/World/') for path in paths + emissions)
                or not 0 < self.intensity_limits[0] <= 1 <= self.intensity_limits[1] < float('inf')):
            raise ValueError('Lighting policy requires distinct indoor targets and valid groups/ranges')
