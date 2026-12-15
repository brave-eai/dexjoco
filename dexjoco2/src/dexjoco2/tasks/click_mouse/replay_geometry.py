"""Recorded geometry inputs; live poses and episode outcomes are excluded."""
from dexjoco2.tasks.common.replay_geometry import (
    GeometryField as Field, geometry_array as array, geometry_scalar as scalar, geometry_mapping as mapping, validate_bounds,
)


FIELDS = (
    Field('task_geometry.local_corners', 'local_corners', mapping(array((8, 3)))),
    Field('task_geometry.pad_lower', 'pad_lower', array((3,))),
    Field('task_geometry.pad_upper', 'pad_upper', array((3,))),
    Field('task_geometry.pad_corner_radius', 'pad_corner_radius', scalar(nonnegative=True)),
)

def validate(values):
    validate_bounds(values, 'pad_lower', 'pad_upper')
    if 2*values['pad_corner_radius'] > min((values['pad_upper']-values['pad_lower'])[:2]):
        raise ValueError('Pad corner radius exceeds its footprint')
