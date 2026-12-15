"""Recorded geometry inputs; live poses and episode outcomes are excluded."""
from dexjoco2.tasks.common.replay_geometry import (
    GeometryField as Field, geometry_array as array,
)


FIELDS = (
    Field('task_geometry.target_tip', '_target_tip', array((3,))),
    Field('task_geometry.tip_local', '_tip_local', array((3,))),
    Field('task_geometry.entrance', '_entrance', array((3,))),
)
