"""Recorded geometry inputs; live poses and episode outcomes are excluded."""
from dexjoco2.tasks.common.replay_geometry import (
    GeometryField as Field, geometry_array as array, geometry_scalar as scalar,
)


FIELDS = (
    Field('task_geometry.button_rest_offset', '_button_rest_offset', array((3,))),
    Field('task_config.tip_length_m', 'config.tip_length_m', scalar(positive=True)),
    Field('task_config.beaker_inner_radius', 'config.beaker_inner_radius', scalar(positive=True)),
    Field('task_config.beaker_b_inner_radius', 'config.beaker_b_inner_radius', scalar(positive=True)),
    Field('task_config.beaker_bottom_z', 'config.beaker_bottom_z', scalar()),
    Field('task_config.beaker_surface_z', 'config.beaker_surface_z', scalar()),
    Field('task_config.beaker_b_surface_z', 'config.beaker_b_surface_z', scalar()),
    Field('task_config.beaker_b_rim_z', 'config.beaker_b_rim_z', scalar()),
)

def validate(values):
    v = {k.removeprefix('config.'): x for k, x in values.items()}
    if not (v['beaker_bottom_z'] < v['beaker_surface_z'] and
            v['beaker_bottom_z'] < v['beaker_b_surface_z'] < v['beaker_b_rim_z']):
        raise ValueError('Invalid pipette liquid planes and receiver rim')
