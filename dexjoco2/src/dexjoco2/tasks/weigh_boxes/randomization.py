"""Pre-physics placement groups and measured work-surface height policy."""
from dexjoco2.randomization.config import PlacementGroup, PlacementPolicy, RelativeLayout, WorkSurface, WorkSurfacePolicy


from .config import BOXES, BIN

APPEARANCE_GROUPS = {'screw_boxes': BOXES}

WORKTOP = '/World/Environment/Workspace/repair_bench/LaminatedWorktop'
POLICY = PlacementPolicy(groups=(
    PlacementGroup('box_a', (BOXES[0],), WORKTOP, (.030, .020), 8.),
    PlacementGroup('box_b', (BOXES[1],), WORKTOP, (.030, .020), 8.),
    PlacementGroup('bin', (BIN,), WORKTOP, (.045, .020), 6.),
), relative_layout=RelativeLayout(('box_a', 'box_b')))

WORK_SURFACE = WorkSurfacePolicy(
    offset_m=.05,
    surfaces=(WorkSurface(
        '/World/Environment/Workspace/repair_bench',
        '/World/Environment/Workspace/repair_bench/LaminatedWorktop',
        0.9, (0.3, 0.4)),),
    carried_roots=(
        *BOXES, BIN,
        '/World/Environment/Background/Props/screwdriver_phillips',
        '/World/Environment/Background/Props/combination_spanner',
        '/World/Environment/Background/Props/socket_set_tray',
        '/World/Environment/Background/Props/sanding_pack_04',
        '/World/Environment/Background/Props/cordless_drill',
        '/World/Environment/Background/Props/oil_bottle_05',
        '/World/Environment/Background/Props/claw_hammer',
    ),
)


# Per-episode physical groups; each group shares one continuous multiplier.
from dexjoco2.randomization.physics_config import (
    PhysicsPolicy, PhysicsGroup, MassScale, FrictionScale,
)

PHYSICS = PhysicsPolicy(groups=(
    PhysicsGroup('box_mass', .1, MassScale(BOXES)),
    PhysicsGroup('box_grip', .1, FrictionScale(tuple(p + '/Looks/Contact' for p in BOXES))),
))

# Environment appearance instances and coordination; authored by build_environment_appearances.py.
ENVIRONMENT_APPEARANCES = {'background': {'background/architecture/ceiling': {'group': 'ceiling', 'include_original': True},
                'background/architecture/concrete_floor': {'group': 'floor', 'include_original': True},
                'background/architecture/double_entry_door': {'group': None, 'include_original': True},
                'background/architecture/fixed_glazing_100': {'group': None, 'include_original': True},
                'background/architecture/fixed_glazing_180': {'group': None, 'include_original': True},
                'background/architecture/wall': {'group': 'room_walls', 'include_original': True},
                'background/architecture/wall_02': {'group': 'room_walls', 'include_original': True},
                'background/furniture/glazing_stock_cradle': {'group': None, 'include_original': True},
                'background/furniture/long_stock_rack': {'group': None, 'include_original': True},
                'background/furniture/rolling_tool_cabinet': {'group': None, 'include_original': True},
                'background/furniture/steel_shelving': {'group': None, 'include_original': True}},
 'workspace': {'workspace/repair_bench': {'group': None, 'include_original': True}}}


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
    )),
    LightingGroup('Main', 'auxiliary', (
        LightTarget('/World/Lighting/Main',
                    emissions=(), fixture=None),
    )),
    LightingGroup('FrontFill', 'auxiliary', (
        LightTarget('/World/Lighting/FrontFill',
                    emissions=(), fixture=None),
    )),
))
