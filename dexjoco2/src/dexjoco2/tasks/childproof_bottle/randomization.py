"""Collection placement ranges for this task; replay restores recorded layouts."""
from dexjoco2.randomization.config import PlacementGroup, PlacementPolicy, WorkSurface, WorkSurfacePolicy


# The authored centre is at world Y=2.82 m, away from the robot (+Y).
# Keep the full +/-3 cm range inside the ego frame at the lowest counter height.
POLICY = PlacementPolicy(groups=(
    PlacementGroup('bottle', ('/World/Objects/TaskBottle',),
        '/World/Environment/Workspace/CashierCounter/Asset/Geometry/countertop', (.03, .03), 30.),
),
)

# One continuous height offset for the complete work area, measured from world ground.
WORK_SURFACE = WorkSurfacePolicy(
    offset_m=.05,
    surfaces=(
        WorkSurface('/World/Environment/Workspace/CashierCounter',
            '/World/Environment/Workspace/CashierCounter/Asset/Geometry/countertop', 0.9, (0.4, 0.55)),
    ),
    carried_roots=(
        '/World/Environment/Workspace/CheckoutSamples',
        '/World/Objects/TaskBottle',
    ),
)


# Per-episode physical groups; each group shares one continuous multiplier.
from dexjoco2.randomization.physics_config import (
    PhysicsPolicy, PhysicsGroup, MassScale, FrictionScale, ConfigScale,
)
from .config import ChildproofBottleConfig

PHYSICS = PhysicsPolicy(groups=(
    PhysicsGroup('bottle_mass', 0.05, MassScale((
        '/World/Objects/TaskBottle/Medicine_Bottle_100mL/Bottle_Assembly',
        '/World/Objects/TaskBottle/Medicine_Bottle_100mL/Cap_Assembly',
    ))),
    PhysicsGroup('cap_grip', 0.1, FrictionScale(('/World/Objects/TaskBottle/PhysicsMaterials/CapGrip',))),
    PhysicsGroup('turn_resistance', 0.1, ConfigScale('task', ChildproofBottleConfig, (
        ('breakaway_torque_nm', 'N*m'),
        ('running_torque_nm', 'N*m'),
    ))),
))

# Environment appearance instances and coordination; authored by build_environment_appearances.py.
ENVIRONMENT_APPEARANCES = {'background': {'background/architecture/ceiling': {'group': 'ceiling', 'include_original': True},
                'background/architecture/east_wall': {'group': 'room_walls', 'include_original': True},
                'background/architecture/north_wall': {'group': 'room_walls', 'include_original': True},
                'background/architecture/pharmacy_floor': {'group': 'floor', 'include_original': True},
                'background/architecture/south_wall': {'group': 'room_walls', 'include_original': True},
                'background/architecture/west_wall': {'group': 'room_walls', 'include_original': True},
                'background/furniture/double_sided_medicine_gondola': {'group': None,
                                                                       'include_original': True}},
 'workspace': {'workspace/cashier_counter': {'group': None, 'include_original': True}}}


# Replay-only indoor illumination; source fixture geometry and exterior lights stay unchanged.
from dexjoco2.randomization.lighting_config import LightTarget, LightingGroup, LightingPolicy

LIGHTING = LightingPolicy(groups=(
    LightingGroup('WallCabinetWestNorth', 'strip', (
        LightTarget('/World/Environment/Background/WallCabinetWestNorth/Asset/InventoryLights/Strip_0/Asset/Light',
                    emissions=('/World/Environment/Background/WallCabinetWestNorth/Asset/InventoryLights/Strip_0/Asset/Looks/diffuser/PreviewSurface.inputs:emissiveColor',), fixture='/World/Environment/Background/WallCabinetWestNorth/Asset/InventoryLights/Strip_0/Asset'),
        LightTarget('/World/Environment/Background/WallCabinetWestNorth/Asset/InventoryLights/Strip_1/Asset/Light',
                    emissions=('/World/Environment/Background/WallCabinetWestNorth/Asset/InventoryLights/Strip_1/Asset/Looks/diffuser/PreviewSurface.inputs:emissiveColor',), fixture='/World/Environment/Background/WallCabinetWestNorth/Asset/InventoryLights/Strip_1/Asset'),
        LightTarget('/World/Environment/Background/WallCabinetWestNorth/Asset/InventoryLights/Strip_2/Asset/Light',
                    emissions=('/World/Environment/Background/WallCabinetWestNorth/Asset/InventoryLights/Strip_2/Asset/Looks/diffuser/PreviewSurface.inputs:emissiveColor',), fixture='/World/Environment/Background/WallCabinetWestNorth/Asset/InventoryLights/Strip_2/Asset'),
        LightTarget('/World/Environment/Background/WallCabinetWestNorth/Asset/InventoryLights/Strip_3/Asset/Light',
                    emissions=('/World/Environment/Background/WallCabinetWestNorth/Asset/InventoryLights/Strip_3/Asset/Looks/diffuser/PreviewSurface.inputs:emissiveColor',), fixture='/World/Environment/Background/WallCabinetWestNorth/Asset/InventoryLights/Strip_3/Asset'),
    )),
    LightingGroup('WallCabinetWest', 'strip', (
        LightTarget('/World/Environment/Background/WallCabinetWest/Asset/InventoryLights/Strip_0/Asset/Light',
                    emissions=('/World/Environment/Background/WallCabinetWest/Asset/InventoryLights/Strip_0/Asset/Looks/diffuser/PreviewSurface.inputs:emissiveColor',), fixture='/World/Environment/Background/WallCabinetWest/Asset/InventoryLights/Strip_0/Asset'),
        LightTarget('/World/Environment/Background/WallCabinetWest/Asset/InventoryLights/Strip_1/Asset/Light',
                    emissions=('/World/Environment/Background/WallCabinetWest/Asset/InventoryLights/Strip_1/Asset/Looks/diffuser/PreviewSurface.inputs:emissiveColor',), fixture='/World/Environment/Background/WallCabinetWest/Asset/InventoryLights/Strip_1/Asset'),
        LightTarget('/World/Environment/Background/WallCabinetWest/Asset/InventoryLights/Strip_2/Asset/Light',
                    emissions=('/World/Environment/Background/WallCabinetWest/Asset/InventoryLights/Strip_2/Asset/Looks/diffuser/PreviewSurface.inputs:emissiveColor',), fixture='/World/Environment/Background/WallCabinetWest/Asset/InventoryLights/Strip_2/Asset'),
        LightTarget('/World/Environment/Background/WallCabinetWest/Asset/InventoryLights/Strip_3/Asset/Light',
                    emissions=('/World/Environment/Background/WallCabinetWest/Asset/InventoryLights/Strip_3/Asset/Looks/diffuser/PreviewSurface.inputs:emissiveColor',), fixture='/World/Environment/Background/WallCabinetWest/Asset/InventoryLights/Strip_3/Asset'),
    )),
    LightingGroup('WallCabinetEast', 'strip', (
        LightTarget('/World/Environment/Background/WallCabinetEast/Asset/InventoryLights/Strip_0/Asset/Light',
                    emissions=('/World/Environment/Background/WallCabinetEast/Asset/InventoryLights/Strip_0/Asset/Looks/diffuser/PreviewSurface.inputs:emissiveColor',), fixture='/World/Environment/Background/WallCabinetEast/Asset/InventoryLights/Strip_0/Asset'),
        LightTarget('/World/Environment/Background/WallCabinetEast/Asset/InventoryLights/Strip_1/Asset/Light',
                    emissions=('/World/Environment/Background/WallCabinetEast/Asset/InventoryLights/Strip_1/Asset/Looks/diffuser/PreviewSurface.inputs:emissiveColor',), fixture='/World/Environment/Background/WallCabinetEast/Asset/InventoryLights/Strip_1/Asset'),
        LightTarget('/World/Environment/Background/WallCabinetEast/Asset/InventoryLights/Strip_2/Asset/Light',
                    emissions=('/World/Environment/Background/WallCabinetEast/Asset/InventoryLights/Strip_2/Asset/Looks/diffuser/PreviewSurface.inputs:emissiveColor',), fixture='/World/Environment/Background/WallCabinetEast/Asset/InventoryLights/Strip_2/Asset'),
        LightTarget('/World/Environment/Background/WallCabinetEast/Asset/InventoryLights/Strip_3/Asset/Light',
                    emissions=('/World/Environment/Background/WallCabinetEast/Asset/InventoryLights/Strip_3/Asset/Looks/diffuser/PreviewSurface.inputs:emissiveColor',), fixture='/World/Environment/Background/WallCabinetEast/Asset/InventoryLights/Strip_3/Asset'),
    )),
    LightingGroup('ceiling', 'ceiling', (
        LightTarget('/World/Environment/Background/CeilingLight_01/Asset/DiffuserEmission',
                    emissions=('/World/Environment/Background/CeilingLight_01/Asset/Looks/diffuser/PreviewSurface.inputs:emissiveColor',), fixture='/World/Environment/Background/CeilingLight_01/Asset'),
        LightTarget('/World/Environment/Background/CeilingLight_02/Asset/DiffuserEmission',
                    emissions=('/World/Environment/Background/CeilingLight_02/Asset/Looks/diffuser/PreviewSurface.inputs:emissiveColor',), fixture='/World/Environment/Background/CeilingLight_02/Asset'),
        LightTarget('/World/Environment/Background/CeilingLight_03/Asset/DiffuserEmission',
                    emissions=('/World/Environment/Background/CeilingLight_03/Asset/Looks/diffuser/PreviewSurface.inputs:emissiveColor',), fixture='/World/Environment/Background/CeilingLight_03/Asset'),
        LightTarget('/World/Environment/Background/CeilingLight_04/Asset/DiffuserEmission',
                    emissions=('/World/Environment/Background/CeilingLight_04/Asset/Looks/diffuser/PreviewSurface.inputs:emissiveColor',), fixture='/World/Environment/Background/CeilingLight_04/Asset'),
        LightTarget('/World/Environment/Background/CeilingLight_05/Asset/DiffuserEmission',
                    emissions=('/World/Environment/Background/CeilingLight_05/Asset/Looks/diffuser/PreviewSurface.inputs:emissiveColor',), fixture='/World/Environment/Background/CeilingLight_05/Asset'),
        LightTarget('/World/Environment/Background/CeilingLight_06/Asset/DiffuserEmission',
                    emissions=('/World/Environment/Background/CeilingLight_06/Asset/Looks/diffuser/PreviewSurface.inputs:emissiveColor',), fixture='/World/Environment/Background/CeilingLight_06/Asset'),
        LightTarget('/World/Environment/Background/CeilingLight_07/Asset/DiffuserEmission',
                    emissions=('/World/Environment/Background/CeilingLight_07/Asset/Looks/diffuser/PreviewSurface.inputs:emissiveColor',), fixture='/World/Environment/Background/CeilingLight_07/Asset'),
        LightTarget('/World/Environment/Background/CeilingLight_08/Asset/DiffuserEmission',
                    emissions=('/World/Environment/Background/CeilingLight_08/Asset/Looks/diffuser/PreviewSurface.inputs:emissiveColor',), fixture='/World/Environment/Background/CeilingLight_08/Asset'),
        LightTarget('/World/Environment/Background/CeilingLight_09/Asset/DiffuserEmission',
                    emissions=('/World/Environment/Background/CeilingLight_09/Asset/Looks/diffuser/PreviewSurface.inputs:emissiveColor',), fixture='/World/Environment/Background/CeilingLight_09/Asset'),
    )),
))
