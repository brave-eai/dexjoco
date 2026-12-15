"""Pre-physics placement groups and measured work-surface height policy."""
from dexjoco2.randomization.config import PlacementGroup, PlacementPolicy, RelativeLayout, WorkSurface, WorkSurfacePolicy


TABLE_PROPS = tuple('/World/Environment/Background/Props/' + name for name in (
    'nutrient_dropper_bottle', 'herb_seed_envelope', 'garden_twine_spool', 'mini_hand_trowel',
    'graphite_pencil', 'sourdough_bread', 'breakfast_plate', 'teaspoon', 'jam_jar',
))


POLICY = PlacementPolicy(groups=(
    PlacementGroup('sprayer', ('/World/Objects/SprayBottle',),
        '/World/Environment/Workspace/Table/Geometry/g_1_task_table_0_collision', (0.01, 0.01), 5.0),
    PlacementGroup('plant', ('/World/Objects/Plant',),
        '/World/Environment/Workspace/Table/Geometry/g_1_task_table_0_collision', (0.01, 0.01), 5.0),
    # Record the two background pots with the table even though their slots are fixed.
    PlacementGroup('snake_plant', ('/World/Objects/SnakePlant',),
        '/World/Environment/Workspace/Table/Geometry/g_1_task_table_0_collision', (0., 0.), 0.),
    PlacementGroup('succulent', ('/World/Objects/Succulent',),
        '/World/Environment/Workspace/Table/Geometry/g_1_task_table_0_collision', (0., 0.), 0.),
), obstacles=TABLE_PROPS, relative_layout=RelativeLayout(('sprayer', 'plant'), axes=(1,)))

WORK_SURFACE = WorkSurfacePolicy(
    offset_m=.05,
    surfaces=(WorkSurface(
        '/World/Environment/Workspace/Table',
        '/World/Environment/Workspace/Table/Geometry/g_1_task_table_0_collision',
        0.75, (0.3, 0.51)),),
    carried_roots=(
        '/World/Objects/SprayBottle',
        '/World/Objects/Plant',
        '/World/Objects/SnakePlant',
        '/World/Objects/Succulent',
        *TABLE_PROPS,
    ),
)


# Per-episode physical groups; each group shares one continuous multiplier.
from dexjoco2.randomization.physics_config import (
    PhysicsPolicy, PhysicsGroup, MassScale, spring,
)

PHYSICS = PhysicsPolicy(groups=(
    PhysicsGroup('bottle_mass', 0.1, MassScale(('/World/Objects/SprayBottle/Body',))),
    PhysicsGroup('trigger_spring', 0.1, spring(('/World/Objects/SprayBottle/TriggerHinge',), angular=True)),
))

# Environment appearance instances and coordination; authored by build_environment_appearances.py.
ENVIRONMENT_APPEARANCES = {'background': {'background/architecture/ceiling': {'group': 'ceiling', 'include_original': True},
                'background/architecture/linen_window_curtains': {'group': None, 'include_original': True},
                'background/architecture/oak_parquet_floor': {'group': 'floor', 'include_original': True},
                'background/architecture/oak_window_frame': {'group': None, 'include_original': True},
                'background/architecture/wall': {'group': 'room_walls', 'include_original': True},
                'background/architecture/window_wall': {'group': 'room_walls', 'include_original': True},
                'background/furniture/accent_armchair': {'group': None, 'include_original': True},
                'background/furniture/linen_sofa': {'group': None, 'include_original': True},
                'background/furniture/media_console': {'group': None, 'include_original': True},
                'background/furniture/oak_coffee_table': {'group': None, 'include_original': True},
                'background/furniture/plant_display_shelf': {'group': None, 'include_original': True},
                'background/furniture/reading_armchair': {'group': None, 'include_original': True},
                'background/furniture/round_side_table': {'group': None, 'include_original': True}},
 'workspace': {'workspace/table': {'group': None, 'include_original': True}}}


# Replay-only indoor illumination; source fixture geometry and exterior lights stay unchanged.
from dexjoco2.randomization.lighting_config import LightTarget, LightingGroup, LightingPolicy

LIGHTING = LightingPolicy(groups=(
    LightingGroup('ceiling', 'ceiling', (
        LightTarget('/World/Environment/Background/Architecture/ceiling_light_01/DiffuserEmission',
                    emissions=('/World/Environment/Background/Architecture/ceiling_light_01/Looks/OpalPolycarbonate/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/Architecture/ceiling_light_01'),
        LightTarget('/World/Environment/Background/Architecture/ceiling_light_02/DiffuserEmission',
                    emissions=('/World/Environment/Background/Architecture/ceiling_light_02/Looks/OpalPolycarbonate/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/Architecture/ceiling_light_02'),
    )),
    LightingGroup('WindowKey', 'auxiliary', (
        LightTarget('/World/Lighting/WindowKey',
                    emissions=(), fixture=None),
    )),
    LightingGroup('SoftFill', 'auxiliary', (
        LightTarget('/World/Lighting/SoftFill',
                    emissions=(), fixture=None),
    )),
))
