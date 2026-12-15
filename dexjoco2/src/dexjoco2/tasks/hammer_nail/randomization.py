"""Pre-physics placement groups and measured work-surface height policy."""
from dexjoco2.randomization.config import PlacementGroup, PlacementPolicy, WorkSurface, WorkSurfacePolicy


POLICY = PlacementPolicy(groups=(
    PlacementGroup('board', ('/World/Objects/Board',),
        '/World/Environment/Workspace/Workbench/Asset/Geometry/steel_workbench_collision', (0.03, 0.03), 10.0),
    PlacementGroup('hammer', ('/World/Objects/Hammer',),
        '/World/Environment/Workspace/Workbench/Asset/Geometry/steel_workbench_collision', (0.05, 0.05), 30.0),
))

WORK_SURFACE = WorkSurfacePolicy(
    offset_m=.05,
    surfaces=(WorkSurface(
        '/World/Environment/Workspace/Workbench',
        '/World/Environment/Workspace/Workbench/Asset/Geometry/steel_workbench_collision',
        0.85, (0.1, 0.2825)),),
    carried_roots=(
        '/World/Objects/Hammer',
        '/World/Objects/Board',
        '/World/Environment/Background/Props/phillips_screwdriver',
        '/World/Environment/Background/Props/slotted_screwdriver',
        '/World/Environment/Background/Props/panel_handsaw',
    ),
)


# Per-episode physical groups; each group shares one continuous multiplier.
from dexjoco2.randomization.physics_config import (
    PhysicsPolicy, PhysicsGroup, MassScale, FrictionScale, UsdScale,
)

PHYSICS = PhysicsPolicy(groups=(
    PhysicsGroup('hammer_mass', 0.1, MassScale(('/World/Objects/Hammer',))),
    PhysicsGroup('handle_grip', 0.1, FrictionScale(('/World/Objects/Hammer/PhysicsMaterials/p_541',))),
    PhysicsGroup('nail_resistance', 0.1, UsdScale(
        ('/World/Objects/Board/NailGuide',),
        (('drive:linear:physics:maxForce', 'N'),),
    )),
))

# Environment appearance instances and coordination; authored by build_environment_appearances.py.
ENVIRONMENT_APPEARANCES = {'background': {'background/architecture/door_windows': {'group': None, 'include_original': True},
                'background/architecture/floor': {'group': 'floor', 'include_original': True},
                'background/architecture/pitched_roof_iron': {'group': None, 'include_original': True},
                'background/furniture/low_table': {'group': None, 'include_original': True},
                'background/furniture/masonry_stove': {'group': None, 'include_original': True},
                'background/furniture/sideboard': {'group': None, 'include_original': True},
                'background/furniture/stool': {'group': None, 'include_original': True},
                'background/furniture/tool_chest': {'group': None, 'include_original': True}},
 'workspace': {'workspace/workbench': {'group': None, 'include_original': True}}}


# Replay-only indoor illumination; source fixture geometry and exterior lights stay unchanged.
from dexjoco2.randomization.lighting_config import LightTarget, LightingGroup, LightingPolicy

LIGHTING = LightingPolicy(groups=(
    LightingGroup('ceiling', 'ceiling', (
        LightTarget('/World/Environment/Background/Architecture/ceiling_light_01/DiffuserEmission',
                    emissions=('/World/Environment/Background/Architecture/ceiling_light_01/Looks/FrostedBulb/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/Architecture/ceiling_light_01'),
    )),
))
