"""Recorded geometry inputs; live poses and episode outcomes are excluded."""
from dexjoco2.tasks.common.replay_geometry import (
    GeometryField as Field, geometry_array as array, geometry_scalar as scalar,
)


FIELDS = (
    Field('task_geometry.hammer_normal', '_hammer_normal', array((3,), unit=True)),
    Field('task_geometry.nail_normal', '_nail_normal', array((3,), unit=True)),
    Field('task_geometry.nail_top', '_nail_top', array((3,))),
    Field('task_geometry.head_radius', '_head_radius', scalar(positive=True)),
)
