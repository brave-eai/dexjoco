"""Recorded geometry inputs; live poses and episode outcomes are excluded."""
from dexjoco2.tasks.common.replay_geometry import (
    GeometryField as Field, geometry_array as array, geometry_sequence as sequence,
    validate_bounds,
)


FIELDS = (
    Field('inner_min', 'inner_min', array((3,))),
    Field('inner_max', 'inner_max', array((3,))),
    Field('task_geometry.local_coms', 'local_coms', array((3, 3))),
    Field('task_geometry.surface_hulls', 'surface_hulls', sequence(array((None, 3)), length=3)),
)

def validate(values):
    validate_bounds(values, 'inner_min', 'inner_max')
