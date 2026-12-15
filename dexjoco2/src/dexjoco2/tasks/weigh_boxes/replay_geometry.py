"""Geometry used for full-box containment in the open bin."""
import numpy as np
from dexjoco2.tasks.common.replay_geometry import GeometryField, geometry_array

FIELDS = (
    GeometryField('task_geometry.box_vertices', 'box_vertices', geometry_array((None, 3))),
    GeometryField('task_geometry.bin_outline', 'outline', geometry_array((None, 2))),
    GeometryField('task_geometry.floor_and_rim', 'floor_and_rim', geometry_array((2,))),
)


def validate(values):
    vertices = values['box_vertices']
    if np.linalg.matrix_rank(vertices - vertices[0]) != 3:
        raise ValueError('Box geometry must span three dimensions')
    polygon = values['outline']
    edges = np.roll(polygon, -1, axis=0) - polygon
    offsets = polygon[None, :, :] - polygon[:, None, :]
    cross = edges[:, None, 0]*offsets[:, :, 1] - edges[:, None, 1]*offsets[:, :, 0]
    if (len(polygon) < 3 or np.any(np.linalg.norm(edges, axis=1) == 0) or
            np.min(cross) < -1e-9 or np.max(cross) <= 0):
        raise ValueError('Bin opening must be a counterclockwise convex polygon')
    if values['floor_and_rim'][0] >= values['floor_and_rim'][1]:
        raise ValueError('Bin rim must be higher than its floor')
