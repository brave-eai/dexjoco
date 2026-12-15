"""Task-owned physical groups. A group draws one continuous uniform multiplier."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class MassScale:
    paths: tuple[str, ...]


@dataclass(frozen=True)
class FrictionScale:
    paths: tuple[str, ...]
    # Restrict a shared material to these collider subtrees using a session copy.
    roots: tuple[str, ...] = ()


@dataclass(frozen=True)
class UsdScale:
    paths: tuple[str, ...]
    attributes: tuple[tuple[str, str], ...]  # USD name, native unit


@dataclass(frozen=True)
class ConfigScale:
    scope: str
    config_class: type
    fields: tuple[tuple[str, str], ...]  # dataclass field, SI unit


@dataclass(frozen=True)
class PhysicsGroup:
    name: str
    spread: float
    target: MassScale | FrictionScale | UsdScale | ConfigScale

    def __post_init__(self):
        if not self.name or not math.isfinite(self.spread) or not 0 < self.spread < 1:
            raise ValueError('Physics group requires a name and a spread in (0, 1)')


@dataclass(frozen=True)
class PhysicsPolicy:
    groups: tuple[PhysicsGroup, ...] = ()

    def __post_init__(self):
        if len({g.name for g in self.groups}) != len(self.groups):
            raise ValueError('Physics group names must be unique')


def spring(paths, *, angular=False, distance=False):
    if distance:
        return UsdScale(paths, (('physxPhysicsDistanceJoint:springStiffness', 'N/m'),
                                ('physxPhysicsDistanceJoint:springDamping', 'N*s/m')))
    axis, units = ('angular', ('N*m/deg', 'N*m*s/deg')) if angular else ('linear', ('N/m', 'N*s/m'))
    return UsdScale(paths, tuple((f'drive:{axis}:physics:{name}', unit)
                               for name, unit in zip(('stiffness', 'damping'), units)))
