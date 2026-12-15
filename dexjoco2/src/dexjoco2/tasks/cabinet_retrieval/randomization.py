"""Collection placement ranges for this task; replay restores recorded layouts."""
from dexjoco2.randomization.config import PlacementGroup, PlacementPolicy, RelativeLayout, WorkSurface, WorkSurfacePolicy
from dexjoco2.randomization.geometry import around_pivot
from dexjoco2.randomization.layout import SceneLayout


POLICY = PlacementPolicy(groups=(
    PlacementGroup('apple', ('/World/Objects/task_apple',),
        '/World/Objects/task_cabinet/Asset/Cabinet_40x60x50cm/MiddleShelf/Contact', (.025, .025), 15.),
    PlacementGroup('corn', ('/World/Objects/task_corn',),
        '/World/Objects/task_cabinet/Asset/Cabinet_40x60x50cm/MiddleShelf/Contact', (.025, .025), 15.),
),
    relative_layout=RelativeLayout(('apple', 'corn'), axes=(0,)),
)


class CabinetSceneLayout(SceneLayout):
    """Keep the corn at -45 degrees on the right and +45 on the left."""

    def _candidate(self, layout_id=0):
        transforms, samples, layout_id = super()._candidate(layout_id)
        if layout_id:
            corn = '/World/Objects/task_corn'
            # Rotate at the authored pivot before transporting it to the
            # sampled slot. SceneLayout.sample then checks the final geometry.
            transforms[corn] = transforms[corn] @ around_pivot(self.base[corn][:3, 3], (0., 0.), 90.)
        return transforms, samples, layout_id


LAYOUT_CLASS = CabinetSceneLayout


# One continuous height offset for the complete work area, measured from world ground.
WORK_SURFACE = WorkSurfacePolicy(
    offset_m=.05,
    surfaces=(
        WorkSurface('/World/Environment/Workspace/task_cabinet_support',
            '/World/Environment/Workspace/task_cabinet_support/Asset/Geometry/one_piece_countertop', 0.80, (0.26, 0.34)),
        WorkSurface('/World/Environment/Background/Furniture/prep_cabinet',
            '/World/Environment/Background/Furniture/prep_cabinet/Asset/Geometry/one_piece_countertop', 0.80, (0.26, 0.34)),
        WorkSurface('/World/Environment/Background/Furniture/sink_cabinet',
            '/World/Environment/Background/Furniture/sink_cabinet/Asset/Geometry/one_piece_countertop_true_cutouts', 0.80, (0.26, 0.34)),
        WorkSurface('/World/Environment/Background/Furniture/stove',
            '/World/Environment/Background/Furniture/stove/Asset/Geometry/ceramic_cooktop', 0.80, (0.22, 0.32)),
        WorkSurface('/World/Environment/Background/Furniture/sterilizer',
            '/World/Environment/Background/Furniture/sterilizer/Asset/Geometry/sterilizer_carcass', 0.80, (0.17, 0.25)),
        WorkSurface('/World/Environment/Workspace/drawer_cabinet',
            '/World/Environment/Workspace/drawer_cabinet/Asset/Geometry/one_piece_countertop', 0.80, (0.65, 0.72)),
    ),
    carried_roots=(
        '/World/Objects/task_cabinet',
        '/World/Objects/task_apple',
        '/World/Objects/task_corn',
        '/World/Environment/Background/Props/dish_rack',
        '/World/Environment/Background/Props/plate_a',
        '/World/Environment/Background/Props/plate_b',
        '/World/Environment/Background/Props/plate_c',
        '/World/Environment/Background/Props/knife_block',
        '/World/Environment/Background/Props/knife_1',
        '/World/Environment/Background/Props/knife_2',
        '/World/Environment/Background/Props/utensil_crock',
        '/World/Environment/Background/Props/turner',
        '/World/Environment/Background/Props/spoon',
        '/World/Environment/Background/Props/cutting_board',
        '/World/Environment/Background/Props/tomato',
        '/World/Environment/Background/Props/carrot',
        '/World/Environment/Background/Props/lemon',
        '/World/Environment/Background/Props/pepper',
        '/World/Environment/Background/Props/oil_bottle',
        '/World/Environment/Background/Props/soap_dispenser',
        '/World/Environment/Background/Props/sponge_tray',
        '/World/Environment/Background/Props/sink_sponge',
    ),
)


# Per-episode physical groups; each group shares one continuous multiplier.
from dexjoco2.randomization.physics_config import (
    PhysicsPolicy, PhysicsGroup, MassScale, FrictionScale,
)

PHYSICS = PhysicsPolicy(groups=(
    PhysicsGroup('corn_mass', 0.1, MassScale(('/World/Objects/task_corn/Asset/Body',))),
    PhysicsGroup('corn_contact', 0.1, FrictionScale(('/World/Objects/task_corn/Asset/Body/Looks/Contact',))),
))

# Environment appearance instances and coordination; authored by build_environment_appearances.py.
ENVIRONMENT_APPEARANCES = {'background': {'background/architecture/ceiling': {'group': 'ceiling', 'include_original': True},
                'background/architecture/door': {'group': None, 'include_original': True},
                'background/architecture/floor': {'group': 'floor', 'include_original': True},
                'background/architecture/wall_east': {'group': 'room_walls', 'include_original': True},
                'background/architecture/wall_north': {'group': 'room_walls', 'include_original': True},
                'background/architecture/wall_south': {'group': 'room_walls', 'include_original': True},
                'background/architecture/wall_west': {'group': 'room_walls', 'include_original': True},
                'background/furniture/dining_chair': {'group': None, 'include_original': True},
                'background/furniture/dining_table': {'group': None, 'include_original': True},
                'background/furniture/pantry_cabinet': {'group': None, 'include_original': True},
                'background/furniture/prep_cabinet': {'group': 'kitchen_worktops', 'include_original': True},
                'background/furniture/sink_cabinet': {'group': 'kitchen_worktops', 'include_original': True},
                'background/furniture/wall_cabinet': {'group': None, 'include_original': True}},
 'workspace': {'workspace/cabinet_support': {'group': 'kitchen_worktops', 'include_original': True},
               'workspace/drawer_cabinet': {'group': 'kitchen_worktops', 'include_original': True}}}


# Replay-only indoor illumination; source fixture geometry and exterior lights stay unchanged.
from dexjoco2.randomization.lighting_config import LightTarget, LightingGroup, LightingPolicy

LIGHTING = LightingPolicy(groups=(
    LightingGroup('ceiling', 'ceiling', (
        LightTarget('/World/Environment/Background/CeilingLight_01/DiffuserEmission',
                    emissions=('/World/Environment/Background/CeilingLight_01/Looks/diffuser/Surface.inputs:emissiveColor',), fixture='/World/Environment/Background/CeilingLight_01'),
    )),
))
