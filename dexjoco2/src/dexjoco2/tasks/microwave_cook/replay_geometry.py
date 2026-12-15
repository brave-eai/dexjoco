"""Recorded geometry inputs; live poses and episode outcomes are excluded."""
from dexjoco2.tasks.common.replay_geometry import (
    GeometryField as Field, geometry_array as array, geometry_mapping as mapping, geometry_scalar as scalar, validate_bounds,
)


FIELDS = (
    Field('cavity_lower', 'cavity_lower', array((3,))),
    Field('cavity_upper', 'cavity_upper', array((3,))),
    Field('containment_points', 'containment_points', mapping(array((None, 3)))),
    Field('target_plate_radius', 'target_plate_radius', scalar(positive=True)),
    Field('target_plate_height', 'target_plate_height', scalar(nonnegative=True)),
    Field('plate_support_geometry', 'plate_support_geometry', mapping(array((2,), positive=True))),
)

def validate(values):
    validate_bounds(values, 'cavity_lower', 'cavity_upper')
    if any(len(points) < 4 for points in values['containment_points'].values()):
        raise ValueError('Containment hulls require at least four points')
