"""Recorded geometry inputs; live poses and episode outcomes are excluded."""
from dexjoco2.tasks.common.replay_geometry import (
    GeometryField as Field, geometry_scalar as scalar, geometry_record as record,
)
from .geometry import SocketGeometry


FIELDS = (
    Field('task_geometry.socket', 'geometry', record(SocketGeometry)),
    Field('task_geometry.trigger_rest_x', '_trigger_rest_x', scalar()),
    Field('thread_pitch_m_per_rev', 'pitch', scalar(positive=True)),
    Field('task_geometry.travel', 'travel', scalar(positive=True)),
    Field('task_geometry.initial_tip_height', 'initial_tip_height', scalar(positive=True)),
)
