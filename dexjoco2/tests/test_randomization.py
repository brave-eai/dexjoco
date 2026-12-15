"""Offline placement, physics and visual sampling with recorded inputs."""
from copy import deepcopy
from itertools import product
import random
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dexjoco2.data.metadata import read_metadata
from dexjoco2.randomization import lighting
from dexjoco2.randomization.config import PlacementGroup, PlacementPolicy
from dexjoco2.randomization.geometry import around_pivot, inside_polygon, overlap, transform_points
from dexjoco2.randomization.layout import SceneLayout
from dexjoco2.randomization.physics import PhysicsRandomization, multiplier
from dexjoco2.randomization.physics_config import PhysicsPolicy
from dexjoco2.randomization.recipes import validate_reset_recipe
from dexjoco2.replay import randomization
from dexjoco2.tasks.insert_usb.randomization import PHYSICS
from examples.replay_demo import bundled_episode


def test_relative_rotation_keeps_pivot_and_support_plane():
    frame = Rotation.from_euler('xyz', [20, -5, 35], degrees=True).as_matrix()
    pivot = np.array([1., 2., 3.])
    matrix = around_pivot(pivot, [.005, -.005], 5, frame)
    np.testing.assert_allclose(transform_points(matrix, pivot), pivot + frame @ [.005, -.005, 0])
    np.testing.assert_allclose(matrix[:3, :3] @ frame[:, 2], frame[:, 2])


def test_support_and_collision_constraints():
    box = np.array(list(product((-1., 1.), repeat=3)))
    assert inside_polygon(box * .5, box, .4)
    assert not inside_polygon(box * .7, box, .4)
    assert overlap(box, box + [1.9, 0, 0])
    assert not overlap(box, box + [2.1, 0, 0])
    assert not overlap(box, box + [0, 0, 2])


def test_layout_restores_recorded_matrices_across_baseline_changes():
    from dexjoco2.data.differences import collect_replay_differences
    layout = SceneLayout.__new__(SceneLayout)
    layout.physics = None
    layout.task, layout.seed, layout.relative_seed = 'example', 0, 0
    layout.policy = PlacementPolicy((PlacementGroup('object', ('/World/object',), '/World/table', (0., 0.), 0.),))
    layout.roots = ('/World/object',)
    layout.base = {'/World/object': np.eye(4)}
    layout.work_surface = SimpleNamespace(recipe=lambda *args, **kwargs: {'offset_m': 0.},
                                         validate=lambda recipe: recipe)
    recipe = layout.nominal_recipe()
    assert layout.validate(recipe) == recipe
    recipe['relative_layout']['enabled'] = True
    recipe['layout_id'] = 3  # A source sampler may have offered additional arrangements.
    layout.base['/World/object'][2, 3] = .1
    with collect_replay_differences() as differences:
        restored = layout.validate(recipe)
    assert restored == recipe and restored is not recipe
    assert [(d['field'], d['source'], d['replay']) for d in differences] == [
        ('layout.layout_id', 3, None), ('layout.root_height./World/object', 0., .1)]
    incomplete = deepcopy(recipe)
    incomplete.pop('relative_layout')
    with pytest.raises(ValueError, match='current scene layout'):
        layout.validate(incomplete)
    invalid = deepcopy(recipe)
    invalid['root_transforms']['/World/object'][2][3] = float('nan')
    with pytest.raises(ValueError):
        layout.validate(invalid)


@pytest.fixture
def demo(tmp_path, monkeypatch):
    monkeypatch.setenv('DEXJOCO2_OUTPUT_ROOT', str(tmp_path))
    return read_metadata(bundled_episode())


@pytest.mark.parametrize('damage', ['pose', 'reflection', 'scale'])
def test_invalid_object_reset_rejected(demo, damage):
    recipe = demo['reset_recipe']
    validate_reset_recipe(recipe)
    if damage == 'pose':
        recipe['task']['usb_pose'][3:] = [0.] * 4
    else:
        transforms = recipe['layout']['root_transforms']
        transforms[next(iter(transforms))] = np.diag([-1. if damage == 'reflection' else 2., 1., 1., 1.]).tolist()
    with pytest.raises(ValueError, match='quaternion|rigid'):
        validate_reset_recipe(recipe)


def test_seeded_physics_stays_within_task_bounds():
    for group in PHYSICS.groups:
        def draw(seed):
            return [multiplier(seed, 'insert_usb', i, group.name, group.spread) for i in range(12)]

        values = draw(7)
        assert values == draw(7) and values != draw(8)
        assert len(set(values)) > 1
        assert all(1 - group.spread <= value <= 1 + group.spread for value in values)


def test_restore_recorded_resistance_after_disabling_randomization():
    group = next(g for g in PHYSICS.groups if g.name == 'axial_resistance')
    physics = PhysicsRandomization(None, 'insert_usb', PhysicsPolicy((group,)))
    physics.configure(True, 5)
    recipe = physics.sample(8)
    original = deepcopy(recipe)
    physics.configure(False, 1)
    assert physics.sample(8)['groups'][group.name]['multiplier'] == 1.
    restored = physics.validate(recipe)
    assert restored == original and restored is not recipe
    resistance = restored['groups'][group.name]
    assert resistance['multiplier'] != 1.
    for field in resistance['values'].values():
        assert field['value'] == pytest.approx(field['base'] * resistance['multiplier'])
    assert recipe == original


def test_disabled_randomization_keeps_recorded_calibration(demo):
    sampler = randomization.ReplayRandomization(SimpleNamespace(random=False), 'insert_usb', demo['episode_id'])
    config = demo['camera_configuration']
    before = deepcopy(config)
    sampler.apply(None)
    assert sampler.camera_configuration(None, config, 'recorded') == before
    assert not sampler.camera_randomized


def test_camera_offsets_respect_limits_and_preserve_calibration(demo, monkeypatch):
    config = demo['camera_configuration']
    before = deepcopy(config)
    parents = {name: np.eye(4) for name in config['cameras']}
    monkeypatch.setattr(randomization, 'camera_frames', lambda *_: (parents, np.eye(3)))

    def sample(episode_id, **options):
        args = SimpleNamespace(random=True, random_seed=42, **options)
        sampler = randomization.ReplayRandomization(args, 'insert_usb', episode_id)
        result = sampler.camera_configuration(None, config, 'recorded')
        for name, row in result['cameras'].items():
            assert row['intrinsic_matrix'] == before['cameras'][name]['intrinsic_matrix']
        return sampler.metadata['kinds']['camera']['selections']

    rows = sample('a')
    assert len(rows) == 3 and rows == sample('a', random_lighting=False)
    assert rows != sample('b')
    for row, fixed in zip(rows, sample('a', random_camera_position=False)):
        assert fixed['position_offset_m'] == [0., 0., 0.]
        assert fixed['rotation_vector_rad'] == row['rotation_vector_rad']
        limit = .03 if row['camera'] == 'ego' else .01
        assert np.max(np.abs(row['position_offset_m'])) <= limit
        if row['camera'] == 'ego':
            assert np.all(np.abs(row['pitch_yaw_roll_degrees']) <= [5, 5, 2])
        else:
            assert row['rotation_angle_degrees'] <= 5
    assert config == before


def test_grouped_appearance_is_stable_across_object_order():
    objects = [dict(object=name, prim_path='/World/' + name, candidates=['original', 'wood', 'metal'])
               for name in ('small', 'medium', 'large', 'board')]
    before = deepcopy(objects)
    groups = {'disks': ('small', 'medium', 'large')}
    rows = randomization.plan_appearances(objects, groups, 'hanoi', random.Random(7))
    assert rows == randomization.plan_appearances(objects[::-1], groups, 'hanoi', random.Random(7))
    disks = [row['selection'] for row in rows if row['sampling_group'] == 'disks']
    assert len(disks) == 3 and len(set(disks)) == 1
    assert objects == before


def test_ceiling_light_offsets_and_tilt_are_bounded():
    for seed in range(12):
        rng = lighting.stream(seed, 'ceiling')
        offset = lighting.displacement(rng, 'ceiling')
        assert np.linalg.norm(offset[:2]) <= .1 and abs(offset[2]) <= .05
        assert np.linalg.norm(lighting.tilt(rng)) <= np.radians(10)
        np.testing.assert_array_equal(offset, lighting.displacement(lighting.stream(seed, 'ceiling'), 'ceiling'))
