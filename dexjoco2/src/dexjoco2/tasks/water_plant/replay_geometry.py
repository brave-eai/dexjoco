"""Recorded geometry inputs; live poses and episode outcomes are excluded."""
import base64
import hashlib
import json
import zlib

import numpy as np

from .geometry import SprayTarget
from dexjoco2.tasks.common.replay_geometry import (
    GeometryField as Field, geometry_array as array,
)


def mesh(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError('Expected vertices and triangle indices')
    points = array((None, 3))(value[0])
    triangles = array((None, 3), nonnegative=True, integer=True)(value[1])
    if len(points) < 3 or np.any(triangles >= len(points)):
        raise ValueError('Triangle index outside mesh vertices')
    return points, triangles


def encode_target(target):
    surfaces = [[name, vertices.tolist(), faces.tolist()] for name, vertices, faces in target.meshes]
    raw = json.dumps(surfaces, separators=(',', ':'), allow_nan=False).encode()
    return base64.b64encode(zlib.compress(raw)).decode('ascii')


def decode_target(value):
    if not isinstance(value, str) or len(value) > 32 * 1024 * 1024:
        raise ValueError('Invalid compressed target geometry')
    stream = zlib.decompressobj()
    try:
        raw = stream.decompress(base64.b64decode(value, validate=True), 32 * 1024 * 1024)
    except zlib.error as exc:
        raise ValueError('Damaged target geometry') from exc
    if not stream.eof or stream.unused_data:
        raise ValueError('Incomplete, oversized or trailing target geometry')
    surfaces = json.loads(raw)
    if not isinstance(surfaces, list):
        raise ValueError('Expected ordered target surfaces')
    meshes = []
    for item in surfaces:
        if not isinstance(item, list) or len(item) != 3 or not isinstance(item[0], str) or not item[0]:
            raise ValueError('Expected a named target surface')
        meshes.append((item[0], *mesh(item[1:])))
    return SprayTarget(meshes)


def target_digest(value):
    return hashlib.sha256(value.encode('ascii')).hexdigest()


FIELDS = (
    Field('task_geometry.mist_bounds', '_mist_visual.bounds', array((2, 3))),
    Field('task_geometry.target_meshes_zlib', '_target', decode_target,
          encode=encode_target, describe_difference=target_digest),
)


def validate(values):
    bounds = values['_mist_visual.bounds']
    if np.any(bounds[0] >= bounds[1]):
        raise ValueError('Invalid finite mist bounds')
