"""Pre-physics placement groups and measured work-surface height policy."""
import numpy as np

from dexjoco2.randomization.config import PlacementGroup, PlacementPolicy, WorkSurface, WorkSurfacePolicy
from dexjoco2.randomization.layout import SceneLayout
from .config import BUN, PLATE, TONGS


POLICY = PlacementPolicy(groups=(
    PlacementGroup('microwave', ('/World/Objects/microwave', '/World/Objects/target_plate'),
        '/World/Environment/Workspace/island/countertop', (0.02, 0.02), 3.0),
    PlacementGroup('meal', (PLATE, BUN, TONGS),
        '/World/Environment/Workspace/island/countertop', (0.02, 0.02), 10.0),
))


class MicrowaveSceneLayout(SceneLayout):
    # Two arrangements within the meal group, with the same jitter for the whole meal.
    layout_count = 2

    def _candidate(self, layout_id=0):
        transforms, samples, _ = super()._candidate()
        if layout_id == 1:
            # The tong root is at the hinge. Swap footprint centers so the plate
            # stays on the worktop rather than extending over its front edge.
            dy = self.points[TONGS][:, 1].mean() - self.points[PLATE][:, 1].mean()
            shift = np.eye(4)
            shift[1, 3] = dy
            for root in (PLATE, BUN):
                transforms[root] = transforms[root] @ shift
            shift[1, 3] = -dy
            transforms[TONGS] = transforms[TONGS] @ shift
        return transforms, samples, layout_id


LAYOUT_CLASS = MicrowaveSceneLayout

WORK_SURFACE = WorkSurfacePolicy(
    offset_m=.05,
    surfaces=(WorkSurface(
        '/World/Environment/Workspace/island',
        '/World/Environment/Workspace/island/countertop',
        0.9, (0.3, 0.5)),),
    carried_roots=(
        '/World/Objects/microwave',
        '/World/Objects/plate',
        '/World/Objects/bun',
        '/World/Objects/target_plate',
        '/World/Objects/food_tongs',
        '/World/Environment/Background/Props/ceramic_spoon_rest',
        '/World/Environment/Background/Props/small_red_apple',
        '/World/Environment/Background/Props/folded_towel',
        '/World/Environment/Background/Props/green_apple',
        '/World/Environment/Background/Props/fruit_bowl',
        '/World/Environment/Background/Props/red_apple',
        '/World/Environment/Background/Props/orange_01',
        '/World/Environment/Background/Props/orange_02',
        '/World/Environment/Background/Props/pear',
    ),
)


# Per-episode physical groups; each group shares one continuous multiplier.
from dexjoco2.randomization.physics_config import (
    PhysicsPolicy, PhysicsGroup, MassScale, FrictionScale, UsdScale, spring,
)

PHYSICS = PhysicsPolicy(groups=(
    PhysicsGroup('plate_mass', 0.1, MassScale(('/World/Objects/plate',))),
    PhysicsGroup('plate_contact', 0.1, FrictionScale(('/World/Objects/plate/Looks/Contact',))),
    PhysicsGroup('door_damping', 0.1, UsdScale(
        ('/World/Objects/microwave/DoorHinge',),
        (('drive:angular:physics:damping', 'N*m*s/deg'),),
    )),
    PhysicsGroup('button_spring', 0.1, spring(('/World/Objects/microwave/ButtonSlide',))),
    PhysicsGroup('tongs_spring', 0.1, spring(('/World/Objects/food_tongs/OpeningHinge',), angular=True)),
    PhysicsGroup('target_plate_mass', 0.1, MassScale(('/World/Objects/target_plate',))),
))

# Environment appearance instances and coordination; authored by build_environment_appearances.py.
ENVIRONMENT_APPEARANCES = {'background': {'background/architecture/ceiling': {'group': 'ceiling', 'include_original': True},
                'background/architecture/door': {'group': None, 'include_original': True},
                'background/architecture/floor': {'group': 'floor', 'include_original': True},
                'background/architecture/skirting': {'group': None, 'include_original': True},
                'background/architecture/wall_01': {'group': 'room_walls', 'include_original': True},
                'background/architecture/wall_02': {'group': 'room_walls', 'include_original': True},
                'background/architecture/wall_03': {'group': 'room_walls', 'include_original': True},
                'background/architecture/wall_04': {'group': 'room_walls', 'include_original': True},
                'background/architecture/window_tall': {'group': None, 'include_original': True},
                'background/architecture/window_wide': {'group': None, 'include_original': True},
                'background/furniture/cabinet': {'group': None, 'include_original': True},
                'background/furniture/chair_01': {'group': None, 'include_original': True},
                'background/furniture/chair_02': {'group': None, 'include_original': True},
                'background/furniture/chair_03': {'group': None, 'include_original': True},
                'background/furniture/chair_04': {'group': None, 'include_original': True},
                'background/furniture/coffee_table': {'group': None, 'include_original': True},
                'background/furniture/dining_table': {'group': None, 'include_original': True},
                'background/furniture/dish_storage': {'group': None, 'include_original': True},
                'background/furniture/disinfection_cabinet': {'group': None, 'include_original': True},
                'background/furniture/sofa': {'group': None, 'include_original': True},
                'background/furniture/television_console': {'group': None, 'include_original': True},
                'background/furniture/wall_cabinet_01': {'group': None, 'include_original': True},
                'background/furniture/wall_cabinet_02': {'group': None, 'include_original': True}},
 'workspace': {'workspace/island': {'group': None, 'include_original': True}}}


# Replay varies the six room downlights. The cavity lamp is fixed to the oven body.
from dexjoco2.randomization.lighting_config import LightTarget, LightingGroup, LightingPolicy

LIGHTING = LightingPolicy(groups=(
    LightingGroup('ceiling', 'ceiling', (
        LightTarget('/World/Lighting/Downlight_0',
                    emissions=('/World/Environment/Background/Architecture/light_fixture/Looks/diffuser/Surface.inputs:emissiveColor',), fixture=None),
        LightTarget('/World/Lighting/Downlight_1',
                    emissions=(), fixture=None),
        LightTarget('/World/Lighting/Downlight_2',
                    emissions=(), fixture=None),
        LightTarget('/World/Lighting/Downlight_3',
                    emissions=(), fixture=None),
        LightTarget('/World/Lighting/Downlight_4',
                    emissions=(), fixture=None),
        LightTarget('/World/Lighting/Downlight_5',
                    emissions=(), fixture=None),
    )),
))
