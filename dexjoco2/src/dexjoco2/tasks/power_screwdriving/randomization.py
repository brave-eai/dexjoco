"""Collection placement ranges for this task; replay restores recorded layouts."""
from dexjoco2.randomization.config import PlacementGroup, PlacementPolicy, WorkSurface, WorkSurfacePolicy


POLICY = PlacementPolicy(groups=(
    PlacementGroup('workpiece', ('/World/Objects/board_screw', '/World/Objects/assembly_fixture'),
        '/World/Fixtures/workbench/Asset/Collisions/Top', (.05, .05), (0., 30.)),
    PlacementGroup('drill', ('/World/Objects/power_drill',),
        '/World/Fixtures/workbench/Asset/Collisions/Top', (.05, .05), 30.),
),
)

# One continuous height offset for the complete work area, measured from world ground.
WORK_SURFACE = WorkSurfacePolicy(
    offset_m=.05,
    surfaces=(
        WorkSurface('/World/Fixtures/workbench',
            '/World/Fixtures/workbench/Asset/Collisions/Top', 0.85, (0.35, 0.5)),
    ),
    carried_roots=(
        '/World/Environment/Background/claw_hammer',
        '/World/Environment/Background/slotted_screwdriver',
        '/World/Environment/Background/phillips_screwdriver',
        '/World/Environment/Background/panel_handsaw',
        '/World/Objects/board_screw',
        '/World/Objects/assembly_fixture',
        '/World/Objects/power_drill',
    ),
)


# Per-episode physical groups; each group shares one continuous multiplier.
from dexjoco2.randomization.physics_config import (
    PhysicsPolicy, PhysicsGroup, MassScale, FrictionScale, spring,
)

PHYSICS = PhysicsPolicy(groups=(
    PhysicsGroup('drill_mass', 0.05, MassScale((
        '/World/Objects/power_drill/Body',
        '/World/Objects/power_drill/Trigger',
        '/World/Objects/power_drill/Spindle',
    ))),
    PhysicsGroup('drill_grip', 0.05, FrictionScale(('/World/Objects/power_drill/Looks/GripFriction',))),
    PhysicsGroup('driver_contact', 0.05, FrictionScale((
        '/World/Objects/power_drill/Looks/DriverFriction',
        '/World/Objects/board_screw/Looks/DriverFriction',
    ))),
    PhysicsGroup('trigger_spring', 0.05, spring(('/World/Objects/power_drill/TriggerJoint',))),
))

# Environment appearance instances and coordination; authored by build_environment_appearances.py.
ENVIRONMENT_APPEARANCES = {'background': {'background/architecture/floor': {'group': 'floor', 'include_original': True},
                'background/architecture/openings': {'group': None, 'include_original': True},
                'background/architecture/pitched_roof_lapwood': {'group': None, 'include_original': True},
                'background/architecture/roof_frame': {'group': None, 'include_original': True},
                'background/architecture/walls': {'group': None, 'include_original': True},
                'background/furniture/finished_low_table': {'group': None, 'include_original': True},
                'background/furniture/finished_sideboard': {'group': None, 'include_original': True},
                'background/furniture/finished_stool': {'group': None, 'include_original': True},
                'background/furniture/tool_chest': {'group': None, 'include_original': True}},
 'workspace': {'workspace/workbench': {'group': None, 'include_original': True}}}


# Replay-only indoor illumination; source fixture geometry and exterior lights stay unchanged.
from dexjoco2.randomization.lighting_config import LightTarget, LightingGroup, LightingPolicy

LIGHTING = LightingPolicy(groups=(
    LightingGroup('ceiling', 'ceiling', (
        LightTarget('/World/Environment/Background/CeilingLight_01/DiffuserEmission',
                    emissions=('/World/Environment/Background/CeilingLight_01/Looks/FrostedBulb/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/CeilingLight_01'),
    )),
))
