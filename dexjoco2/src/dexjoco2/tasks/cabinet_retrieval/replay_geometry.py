"""Recorded geometry inputs; live poses and episode outcomes are excluded."""
from dexjoco2.tasks.common.replay_geometry import (
    GeometryField as Field, geometry_array as array, geometry_mapping as mapping,
)


FIELDS = (
    Field('retrieval_region.object_local_samples', 'visibility_points', mapping(array((None, 3)))),
)

def validate(values):
    if any(not 4 <= len(p) <= 8192 for p in values['visibility_points'].values()):
        raise ValueError('Invalid visibility surface sample count')
