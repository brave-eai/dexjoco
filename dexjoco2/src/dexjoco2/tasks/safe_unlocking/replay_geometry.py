"""Recorded geometry inputs; live poses and episode outcomes are excluded."""
from dexjoco2.tasks.common.replay_geometry import (
    GeometryField as Field, geometry_array as array,
)


FIELDS = (
    Field('task_geometry.local_rotations', '_local_rotations', array((2, 4), unit=True)),
    Field('task_geometry.button_anchors', '_button_anchors', array((12, 3))),
    Field('task_geometry.joint_anchors', '_joint_anchors', array((2, 2, 3))),
)
