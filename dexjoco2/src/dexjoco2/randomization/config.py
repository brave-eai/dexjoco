"""Placement declarations; distances are metres and angles are degrees."""
from dataclasses import dataclass
from itertools import permutations
import math


@dataclass(frozen=True)
class PlacementGroup:
    name: str
    roots: tuple[str, ...]
    support: str
    xy: tuple[float, float]
    # A scalar means +/- yaw; a pair specifies (minimum, maximum).
    yaw: float | tuple[float, float]
    # A support can move with an earlier group (card on POS).
    parent: str | None = None
    support_margin: float = .001
    # Only the contact footprint, rather than a tall object's silhouette,
    # needs to lie on the support. Defaults to every root's full footprint.
    footprint: tuple[str, ...] = ()
    surface_aligned: bool = False

    def __post_init__(self):
        if not self.name or not self.roots or len(set(self.roots)) != len(self.roots):
            raise ValueError('Placement groups require a name and distinct roots')
        if len(self.xy) != 2 or any(not math.isfinite(v) or v < 0 for v in (*self.xy, self.support_margin)):
            raise ValueError('Placement ranges must be finite and nonnegative')
        bounds = self.yaw_range
        if len(bounds) != 2 or any(not math.isfinite(v) for v in bounds) or bounds[0] > bounds[1]:
            raise ValueError('Yaw range must have finite, ordered bounds')
        if any(not p.startswith('/World/') for p in (*self.roots, self.support, *self.footprint)):
            raise ValueError('Placement paths must be absolute World paths')

    @property
    def yaw_range(self):
        return self.yaw if isinstance(self.yaw, tuple) else (-self.yaw, self.yaw)


@dataclass(frozen=True)
class RelativeLayout:
    """Permute named groups between their authored slots (identity is layout 0).

    Each group's first root defines its slot. Only the selected world horizontal
    axes move; height, orientation and all within-group offsets are preserved.
    """
    groups: tuple[str, ...]
    axes: tuple[int, ...] = (0, 1)

    def __post_init__(self):
        if len(self.groups) < 2 or len(set(self.groups)) != len(self.groups):
            raise ValueError('Relative layouts require at least two distinct groups')
        if not self.axes or len(set(self.axes)) != len(self.axes) or any(type(a) is not int or a not in (0, 1) for a in self.axes):
            raise ValueError('Relative layout axes must be distinct horizontal axes')

    @property
    def permutations(self):
        return tuple(permutations(self.groups))


@dataclass(frozen=True)
class PlacementPolicy:
    groups: tuple[PlacementGroup, ...]
    max_attempts: int = 512
    relative_layout: RelativeLayout | None = None
    obstacles: tuple[str, ...] = ()

    def __post_init__(self):
        seen = set()
        for group in self.groups:
            if group.name in seen or (group.parent is not None and group.parent not in seen):
                raise ValueError('Group names must be unique; parents must precede children')
            seen.add(group.name)
        if self.max_attempts < 1:
            raise ValueError('max_attempts must be positive')
        if self.relative_layout is not None:
            groups = {g.name: g for g in self.groups}
            if any(name not in groups or groups[name].parent is not None
                   or groups[name].surface_aligned for name in self.relative_layout.groups):
                raise ValueError('Relative layouts require independent horizontal placement groups')
            if len({groups[name].support for name in self.relative_layout.groups}) != 1:
                raise ValueError('Relative layout groups must share a support')
            roots = [p for name in self.relative_layout.groups for p in groups[name].roots]
            if any(p == q or p.startswith(q + '/') or q.startswith(p + '/')
                   for i, p in enumerate(roots) for q in roots[i+1:]):
                raise ValueError('Relative layout roots must not overlap')


@dataclass(frozen=True)
class WorkSurface:
    root: str
    surface: str
    baseline_m: float
    stretch_band: tuple[float, float]

    def __post_init__(self):
        low, high = self.stretch_band
        if (not self.root.startswith('/World/') or not self.surface.startswith(self.root + '/')
                or not all(math.isfinite(v) for v in (self.baseline_m, low, high))
                or not low < high < self.baseline_m):
            raise ValueError('Invalid work surface or vertical stretch band')


@dataclass(frozen=True)
class WorkSurfacePolicy:
    surfaces: tuple[WorkSurface, ...]
    carried_roots: tuple[str, ...]
    offset_m: float = .05

    def __post_init__(self):
        if not self.surfaces or not math.isfinite(self.offset_m) or self.offset_m < 0:
            raise ValueError('Work surfaces require a finite nonnegative height range')
        roots = [s.root for s in self.surfaces] + list(self.carried_roots)
        if any(not p.startswith('/World/') for p in roots) or any(
                p == q or p.startswith(q + '/') or q.startswith(p + '/')
                for i, p in enumerate(roots) for q in roots[i+1:]):
            raise ValueError('Work surfaces and carried roots must not overlap')
        if any(s.stretch_band[1] - s.stretch_band[0] <= self.offset_m for s in self.surfaces):
            raise ValueError('Stretch bands must remain positive at the minimum height')
