"""Recorded geometry inputs; live poses and episode outcomes are excluded."""
import numpy as np
from dexjoco2.tasks.common.replay_geometry import (
    GeometryField as Field, geometry_array as array, geometry_scalar as scalar, geometry_record as record,
)
from .geometry import SwipeGeometry

def rotations(value):
    from scipy.spatial.transform import Rotation
    quaternions = array((4, 4), unit=True)(value)
    # Already-normalized source quaternions must not be normalized a second time.
    return [Rotation(q, normalize=False) for q in quaternions]


FIELDS = (
    Field('detector_geometry', 'geometry', record(SwipeGeometry)),
    Field('swipe_assist.geometry.card_half_size_m', 'guide.geometry.half_size', array((3,), positive=True), mirrors=('drop_geometry.card_half_size_m',)),
    Field('swipe_assist.geometry.slot_bounds_m', 'guide.geometry.bounds', array((2, 3))),
    Field('swipe_assist.geometry.capture_half_length_m', 'guide.geometry.capture_half_length', scalar(positive=True)),
    Field('swipe_assist.geometry.opening_m', 'guide.geometry.opening', array((4,))),
    Field('swipe_assist.geometry.orientations_xyzw', 'guide.geometry.orientations', rotations, encode=lambda v: [r.as_quat().tolist() for r in v]),
    Field('drop_geometry.worktop_height_m', 'worktop_height', scalar()),
)

def validate(values):
    bounds = values['guide.geometry.bounds']
    if (np.any(bounds[0] >= bounds[1])
            or not 0 < values['guide.geometry.capture_half_length'] < bounds[1, 1]):
        raise ValueError('Invalid slot bounds/capture extent')
