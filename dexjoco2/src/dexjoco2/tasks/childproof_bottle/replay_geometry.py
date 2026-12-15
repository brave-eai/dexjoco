"""Recorded geometry inputs; live poses and episode outcomes are excluded."""
from dexjoco2.tasks.common.replay_geometry import (
    GeometryField as Field, geometry_array as array, geometry_scalar as scalar,
)


FIELDS = (
    Field('task_geometry.cap_anchor', '_cap_anchor', array((3,))),
    Field('task_geometry.skirt_points', '_skirt_points', array((None, 3))),
    Field('task_geometry.rim_z', '_rim_z', scalar()),
)
