"""Pre-physics placement groups and measured work-surface height policy."""
from dexjoco2.randomization.config import PlacementGroup, PlacementPolicy, RelativeLayout, WorkSurface, WorkSurfacePolicy


POLICY = PlacementPolicy(groups=(
    PlacementGroup('basket', ('/World/Objects/Basket',),
        '/World/Environment/Workspace/Counter/Asset/Geometry/g_47_arch_checkout_stone_worktop', (0.05, 0.05), 15.0),
    PlacementGroup('soda', ('/World/Objects/Soda',),
        '/World/Environment/Workspace/Counter/Asset/Geometry/g_47_arch_checkout_stone_worktop', (0.05, 0.05), 30.0),
), relative_layout=RelativeLayout(('basket', 'soda'), axes=(0,)))

WORK_SURFACE = WorkSurfacePolicy(
    offset_m=.05,
    surfaces=(WorkSurface(
        '/World/Environment/Workspace/Counter',
        '/World/Environment/Workspace/Counter/Asset/Geometry/g_47_arch_checkout_stone_worktop',
        0.85, (0.3, 0.436)),),
    carried_roots=(
        '/World/Objects/Basket',
        '/World/Objects/Soda',
        '/World/Environment/Background/Props/pos_terminal_mounted_checkout',
    ),
)


# Per-episode physical groups; each group shares one continuous multiplier.
from dexjoco2.randomization.physics_config import (
    PhysicsPolicy, PhysicsGroup, MassScale, FrictionScale,
)

PHYSICS = PhysicsPolicy(groups=(
    PhysicsGroup('basket_mass', 0.1, MassScale(('/World/Objects/Basket/Body', '/World/Objects/Basket/Handle'))),
    PhysicsGroup('soda_mass', 0.1, MassScale(('/World/Objects/Soda',))),
    PhysicsGroup('handle_grip', 0.1, FrictionScale((
        '/World/Objects/Basket/PhysicsMaterial',
    ), roots=('/World/Objects/Basket/Handle',))),
))

# Environment appearance instances and coordination; authored by build_environment_appearances.py.
ENVIRONMENT_APPEARANCES = {'background': {'background/architecture/floor': {'group': 'floor', 'include_original': True},
                'background/architecture/walls': {'group': 'room_walls', 'include_original': True},
                'background/furniture/east_shelving': {'group': None, 'include_original': True},
                'background/furniture/gondola_1_east': {'group': None, 'include_original': True},
                'background/furniture/gondola_1_west': {'group': None, 'include_original': True},
                'background/furniture/gondola_2_east': {'group': None, 'include_original': True},
                'background/furniture/gondola_2_west': {'group': None, 'include_original': True},
                'background/furniture/gondola_3_east': {'group': None, 'include_original': True},
                'background/furniture/gondola_3_west': {'group': None, 'include_original': True},
                'background/furniture/north_left_shelving': {'group': None, 'include_original': True},
                'background/furniture/north_right_shelving': {'group': None, 'include_original': True},
                'background/furniture/west_refrigerator': {'group': None, 'include_original': True}},
 'workspace': {'workspace/checkout_counter': {'group': None, 'include_original': True}}}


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
))
