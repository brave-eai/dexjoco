"""Pre-physics placement groups and measured work-surface height policy."""
from dexjoco2.randomization.config import PlacementGroup, PlacementPolicy, WorkSurface, WorkSurfacePolicy


# Same-number disk palettes have three distinct colors; the board is independent.
APPEARANCE_GROUPS = {'disks': ('small_disk', 'medium_disk', 'large_disk')}


POLICY = PlacementPolicy(groups=(
    PlacementGroup('board_and_disks', ('/World/Objects/hanoi_board', '/World/Objects/small_disk', '/World/Objects/medium_disk', '/World/Objects/large_disk'),
        '/World/Environment/Workspace/table/Geometry/g_0_task_table__solid_wood_top', (0.03, 0.03), 5.0),
))


WORK_SURFACE = WorkSurfacePolicy(
    offset_m=.05,
    surfaces=(WorkSurface(
        '/World/Environment/Workspace/table',
        '/World/Environment/Workspace/table/Geometry/g_0_task_table__solid_wood_top',
        0.75, (0.3, 0.53)),),
    carried_roots=(
        '/World/Objects/hanoi_board',
        '/World/Objects/medium_disk',
        '/World/Objects/large_disk',
        '/World/Objects/small_disk',
        '/World/Environment/Background/Props/figure_03',
        '/World/Environment/Background/Props/block_03',
        '/World/Environment/Background/Props/doll_03',
        '/World/Environment/Background/Props/car_03',
    ),
)


# Per-episode physical groups; each group shares one continuous multiplier.
from dexjoco2.randomization.physics_config import (
    PhysicsPolicy, PhysicsGroup, MassScale, FrictionScale,
)

PHYSICS = PhysicsPolicy(groups=(
    PhysicsGroup('disk_mass', 0.1, MassScale((
        '/World/Objects/small_disk/Body',
        '/World/Objects/medium_disk/Body',
        '/World/Objects/large_disk/Body',
    ))),
    PhysicsGroup('disk_contact', 0.1, FrictionScale((
        '/World/Objects/small_disk/Looks/Contact',
        '/World/Objects/medium_disk/Looks/Contact',
        '/World/Objects/large_disk/Looks/Contact',
    ))),
))

# Environment appearance instances and coordination; authored by build_environment_appearances.py.
ENVIRONMENT_APPEARANCES = {'background': {'background/architecture/floor': {'group': 'floor', 'include_original': True},
                'background/architecture/wall': {'group': 'room_walls', 'include_original': True},
                'background/architecture/wall_02': {'group': 'room_walls', 'include_original': True},
                'background/architecture/wall_03': {'group': 'room_walls', 'include_original': True},
                'background/architecture/wall_04': {'group': 'room_walls', 'include_original': True}},
 'workspace': {'workspace/table': {'group': None, 'include_original': True}}}


# Replay-only indoor illumination; source fixture geometry and exterior lights stay unchanged.
from dexjoco2.randomization.lighting_config import LightTarget, LightingGroup, LightingPolicy

LIGHTING = LightingPolicy(groups=(
    LightingGroup('ceiling', 'ceiling', (
        LightTarget('/World/Environment/Background/Architecture/ceiling_light_01/DiffuserEmission',
                    emissions=('/World/Environment/Background/Architecture/ceiling_light_01/Looks/m_56/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/Architecture/ceiling_light_01'),
        LightTarget('/World/Environment/Background/Architecture/ceiling_light_02/DiffuserEmission',
                    emissions=('/World/Environment/Background/Architecture/ceiling_light_02/Looks/m_58/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/Architecture/ceiling_light_02'),
        LightTarget('/World/Environment/Background/Architecture/ceiling_light_03/DiffuserEmission',
                    emissions=('/World/Environment/Background/Architecture/ceiling_light_03/Looks/m_60/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/Architecture/ceiling_light_03'),
        LightTarget('/World/Environment/Background/Architecture/ceiling_light_04/DiffuserEmission',
                    emissions=('/World/Environment/Background/Architecture/ceiling_light_04/Looks/m_62/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/Architecture/ceiling_light_04'),
    )),
))
