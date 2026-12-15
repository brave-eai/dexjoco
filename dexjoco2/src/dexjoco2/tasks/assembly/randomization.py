"""Pre-physics placement groups and measured work-surface height policy."""
from dexjoco2.randomization.config import PlacementGroup, PlacementPolicy, RelativeLayout, WorkSurface, WorkSurfacePolicy


POLICY = PlacementPolicy(groups=(
    PlacementGroup('workpiece', ('/World/Objects/Workpiece',),
        '/World/Environment/Workspace/task_workbench/Geometry/plywood_worktop', (0.02, 0.02), 10.0),
    PlacementGroup('rod', ('/World/Objects/Rod',),
        '/World/Environment/Workspace/task_workbench/Geometry/plywood_worktop', (0.02, 0.02), 10.0),
), relative_layout=RelativeLayout(('workpiece', 'rod'), axes=(0,)))

WORK_SURFACE = WorkSurfacePolicy(
    offset_m=.05,
    surfaces=(WorkSurface(
        '/World/Environment/Workspace/task_workbench',
        '/World/Environment/Workspace/task_workbench/Geometry/plywood_worktop',
        0.9, (0.3, 0.53)),),
    carried_roots=(
        '/World/Objects/Workpiece',
        '/World/Objects/Rod',
    ),
)


# Per-episode physical groups; each group shares one continuous multiplier.
from dexjoco2.randomization.physics_config import (
    PhysicsPolicy, PhysicsGroup, MassScale, FrictionScale,
)

PHYSICS = PhysicsPolicy(groups=(
    PhysicsGroup('rod_mass', 0.05, MassScale(('/World/Objects/Rod',))),
    PhysicsGroup('workpiece_mass', 0.05, MassScale(('/World/Objects/Workpiece',))),
    PhysicsGroup('assembly_contact', 0.05, FrictionScale((
        '/World/Objects/Rod/PhysicsMaterial',
        '/World/Objects/Workpiece/PhysicsMaterial',
    ))),
))

# Environment appearance instances and coordination; authored by build_environment_appearances.py.
ENVIRONMENT_APPEARANCES = {'background': {'background/architecture/ceiling': {'group': 'ceiling', 'include_original': True},
                'background/architecture/factory_floor': {'group': 'floor', 'include_original': True},
                'background/architecture/wall_east_windows': {'group': 'room_walls',
                                                              'include_original': True},
                'background/architecture/wall_north_windows': {'group': 'room_walls',
                                                               'include_original': True},
                'background/architecture/wall_south': {'group': 'room_walls', 'include_original': True},
                'background/architecture/wall_west_door': {'group': 'room_walls', 'include_original': True},
                'background/furniture/conveyor_belt_line': {'group': None, 'include_original': True},
                'background/furniture/conveyor_roller_tail': {'group': None, 'include_original': True},
                'background/furniture/steel_rack_heavy': {'group': None, 'include_original': True},
                'background/furniture/steel_rack_light': {'group': None, 'include_original': True}},
 'workspace': {'workspace/worktable_assembly': {'group': None, 'include_original': True}}}


# Replay-only indoor illumination; source fixture geometry and exterior lights stay unchanged.
from dexjoco2.randomization.lighting_config import LightTarget, LightingGroup, LightingPolicy

LIGHTING = LightingPolicy(groups=(
    LightingGroup('ceiling', 'ceiling', (
        LightTarget('/World/Environment/Background/Architecture/ceiling_light_01/DiffuserEmission',
                    emissions=('/World/Environment/Background/Architecture/ceiling_light_01/Looks/OpalPolycarbonate/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/Architecture/ceiling_light_01'),
        LightTarget('/World/Environment/Background/Architecture/ceiling_light_02/DiffuserEmission',
                    emissions=('/World/Environment/Background/Architecture/ceiling_light_02/Looks/OpalPolycarbonate/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/Architecture/ceiling_light_02'),
        LightTarget('/World/Environment/Background/Architecture/ceiling_light_03/DiffuserEmission',
                    emissions=('/World/Environment/Background/Architecture/ceiling_light_03/Looks/OpalPolycarbonate/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/Architecture/ceiling_light_03'),
        LightTarget('/World/Environment/Background/Architecture/ceiling_light_04/DiffuserEmission',
                    emissions=('/World/Environment/Background/Architecture/ceiling_light_04/Looks/OpalPolycarbonate/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/Architecture/ceiling_light_04'),
        LightTarget('/World/Environment/Background/Architecture/ceiling_light_05/DiffuserEmission',
                    emissions=('/World/Environment/Background/Architecture/ceiling_light_05/Looks/OpalPolycarbonate/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/Architecture/ceiling_light_05'),
        LightTarget('/World/Environment/Background/Architecture/ceiling_light_06/DiffuserEmission',
                    emissions=('/World/Environment/Background/Architecture/ceiling_light_06/Looks/OpalPolycarbonate/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/Architecture/ceiling_light_06'),
        LightTarget('/World/Environment/Background/Architecture/ceiling_light_07/DiffuserEmission',
                    emissions=('/World/Environment/Background/Architecture/ceiling_light_07/Looks/OpalPolycarbonate/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/Architecture/ceiling_light_07'),
        LightTarget('/World/Environment/Background/Architecture/ceiling_light_08/DiffuserEmission',
                    emissions=('/World/Environment/Background/Architecture/ceiling_light_08/Looks/OpalPolycarbonate/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/Architecture/ceiling_light_08'),
        LightTarget('/World/Environment/Background/Architecture/ceiling_light_09/DiffuserEmission',
                    emissions=('/World/Environment/Background/Architecture/ceiling_light_09/Looks/OpalPolycarbonate/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/Architecture/ceiling_light_09'),
    )),
    LightingGroup('work', 'auxiliary', (
        LightTarget('/World/Lighting/WorkLight0',
                    emissions=(), fixture=None),
        LightTarget('/World/Lighting/WorkLight1',
                    emissions=(), fixture=None),
        LightTarget('/World/Lighting/WorkLight2',
                    emissions=(), fixture=None),
        LightTarget('/World/Lighting/WorkLight3',
                    emissions=(), fixture=None),
    )),
))
