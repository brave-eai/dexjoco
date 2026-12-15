"""Recorded geometry inputs; live poses and episode outcomes are excluded."""
from dexjoco2.tasks.common.replay_geometry import (
    GeometryField as Field, geometry_record as record,
)
from .geometry import BasketGeometry


FIELDS = (
    Field('geometry', 'geometry', record(BasketGeometry)),
)
