"""Collection placement ranges for this task; replay restores recorded layouts."""
from dexjoco2.randomization.config import PlacementGroup, PlacementPolicy, WorkSurface, WorkSurfacePolicy


POLICY = PlacementPolicy(groups=(
    PlacementGroup('pos_and_card', ('/World/Objects/pos_center', '/World/Objects/bank_card'),
        '/World/Environment/Workspace/service_counter/continuous_stone_worktop', (.05, .05), 15.,
        footprint=('/World/Objects/pos_center/Collisions/Feet',)),
    PlacementGroup('card_relative', ('/World/Objects/bank_card',),
        '/World/Objects/pos_center/Collisions/Body/Printer', (.005, .005), 5.,
        parent='pos_and_card', support_margin=.002, surface_aligned=True),
),
)

# One continuous height offset for the complete work area, measured from world ground.
WORK_SURFACE = WorkSurfacePolicy(
    offset_m=.05,
    surfaces=(
        WorkSurface('/World/Environment/Workspace/service_counter',
            '/World/Environment/Workspace/service_counter/continuous_stone_worktop', 0.95, (0.24, 0.34)),
    ),
    carried_roots=(
        '/World/Environment/Background/counter_ordering_terminal',
        '/World/Environment/Background/counter_cash_drawer',
        '/World/Environment/Background/counter_ordering_cables',
        '/World/Environment/Background/counter_burger_carton',
        '/World/Environment/Background/counter_receipt_printer',
        '/World/Environment/Background/counter_serving_tray',
        '/World/Environment/Background/counter_takeaway_bag',
        '/World/Environment/Background/counter_drink_cup',
        '/World/Environment/Background/counter_napkins',
        '/World/Objects/pos_center',
        '/World/Objects/bank_card',
    ),
)


# Per-episode physical groups; each group shares one continuous multiplier.
from dexjoco2.randomization.physics_config import (
    PhysicsPolicy, PhysicsGroup, MassScale, FrictionScale, ConfigScale,
)
from .config import SwipeGuideConfig

PHYSICS = PhysicsPolicy(groups=(
    PhysicsGroup('card_mass', 0.05, MassScale(('/World/Objects/bank_card',))),
    PhysicsGroup('slot_friction', 0.05, FrictionScale(('/World/Objects/pos_center/Looks/SlotFriction',))),
    PhysicsGroup('slide_resistance', 0.1, ConfigScale('guide', SwipeGuideConfig, (
        ('slide_damping', 'N*s/m'),
        ('slide_force', 'N'),
    ))),
))

# Environment appearance instances and coordination; authored by build_environment_appearances.py.
ENVIRONMENT_APPEARANCES = {'background': {'background/architecture/ceiling': {'group': 'ceiling', 'include_original': True},
                'background/architecture/east_wall': {'group': 'room_walls', 'include_original': True},
                'background/architecture/north_wall': {'group': 'room_walls', 'include_original': True},
                'background/architecture/restroom_door': {'group': None, 'include_original': True},
                'background/architecture/south_wall': {'group': 'room_walls', 'include_original': True},
                'background/architecture/tiled_floor': {'group': 'floor', 'include_original': True},
                'background/architecture/west_wall': {'group': 'room_walls', 'include_original': True},
                'background/furniture/banquette_booth': {'group': None, 'include_original': True},
                'background/furniture/condiment_cabinet': {'group': None, 'include_original': True},
                'background/furniture/dining_chair': {'group': None, 'include_original': True},
                'background/furniture/dining_table': {'group': None, 'include_original': True},
                'background/furniture/dining_table_long': {'group': None, 'include_original': True},
                'background/furniture/waste_sorting_station': {'group': None, 'include_original': True}},
 'workspace': {'workspace/checkout_counter': {'group': None, 'include_original': True}}}


# Replay-only indoor illumination; source fixture geometry and exterior lights stay unchanged.
from dexjoco2.randomization.lighting_config import LightTarget, LightingGroup, LightingPolicy

LIGHTING = LightingPolicy(groups=(
    LightingGroup('ceiling', 'ceiling', (
        LightTarget('/World/Environment/Background/CeilingLight_01/DiffuserEmission',
                    emissions=('/World/Environment/Background/CeilingLight_01/Looks/diffuser/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/CeilingLight_01'),
        LightTarget('/World/Environment/Background/CeilingLight_02/DiffuserEmission',
                    emissions=('/World/Environment/Background/CeilingLight_02/Looks/diffuser/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/CeilingLight_02'),
        LightTarget('/World/Environment/Background/CeilingLight_04/DiffuserEmission',
                    emissions=('/World/Environment/Background/CeilingLight_04/Looks/diffuser/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/CeilingLight_04'),
        LightTarget('/World/Environment/Background/CeilingLight_03/DiffuserEmission',
                    emissions=('/World/Environment/Background/CeilingLight_03/Looks/diffuser/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/CeilingLight_03'),
    )),
))
