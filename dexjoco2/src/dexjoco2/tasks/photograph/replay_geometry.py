"""Recorded geometry inputs; live poses and episode outcomes are excluded."""
from dexjoco2.tasks.common.replay_geometry import (
    GeometryField as Field, geometry_array as array,
)


FIELDS = (
    Field('subject_world_corners', 'subject_corners', array((8, 3))),
    Field('subject_visibility_points', 'visibility_points', array((3, 3))),
    Field('lens_position', 'lens_position', array((3,))),
    Field('optics', '_optics', array((3,), positive=True)),
)
