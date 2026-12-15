"""Recorded geometry inputs; live poses and episode outcomes are excluded."""
import numpy as np
from dexjoco2.tasks.common.replay_geometry import (
    GeometryField as Field, geometry_array as array, geometry_scalar as scalar, geometry_sequence as sequence,
)

FIELDS = (
    Field('right_post', 'post', array((3,))),
    Field('post_radius', 'post_radius', scalar(positive=True)),
    Field('post_top', 'post_top', scalar()),
    Field('diameters', 'diameters', array((3,), positive=True)),
    Field('heights', 'heights', array((3,), positive=True)),
    Field('holes', 'holes', array((3,), positive=True)),
    Field('bore_profiles', 'bore_profiles', sequence(array((None, 2)), length=3)),
    Field('collision_hole_sides', 'hole_sides', array((3,), positive=True, integer=True)),
    Field('task_geometry.outer_profiles', 'outer_profiles', sequence(array((None, 2)), length=3)),
    Field('task_geometry.outer_sides', 'outer_sides', array((3,), positive=True, integer=True)),
)

def validate(v):
    if (not np.all(np.diff(v['diameters']) > 0) or np.any(v['diameters'] <= v['holes'])
            or v['post_top'] <= v['post'][2] or v['post_radius'] <= 0):
        raise ValueError('Invalid disk/board dimensions')
    for i, (outer, bore) in enumerate(zip(v['outer_profiles'], v['bore_profiles'])):
        height = v['heights'][i]
        for profile in (outer, bore):
            if (len(profile) < 2 or not np.isfinite(profile).all()
                    or not np.all(np.diff(profile[:, 0]) > 0) or np.any(profile[:, 1] <= 0)
                    or not np.allclose(profile[[0, -1], 0], [-height/2, height/2], atol=1e-8, rtol=0)):
                raise ValueError('Invalid disk profile')
        sections = np.union1d(outer[:, 0], bore[:, 0])
        if (v['hole_sides'][i] < 3 or v['outer_sides'][i] < 3
                or not np.isclose(2*bore[:, 1].min(), v['holes'][i], atol=1e-8, rtol=0)
                or not np.isclose(2*outer[:, 1].max(), v['diameters'][i], atol=1e-8, rtol=0)
                or np.any(np.interp(sections, *outer.T) <= np.interp(sections, *bore.T))):
            raise ValueError('Inconsistent disk dimensions and profiles')
