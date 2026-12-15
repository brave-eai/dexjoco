"""Ego-camera visibility and corn contact measurements."""

import numpy as np
from scipy.spatial.transform import Rotation
from .geometry import checked_pose


def corn_touches_floor(report, corn_actor, floor_collider, lost_event):
    headers, contacts = report[:2]
    for header in headers:
        if header.type == lost_event:
            continue
        if ((header.actor0 == corn_actor and header.collider1 == floor_collider)
                or (header.actor1 == corn_actor and header.collider0 == floor_collider)):
            start = header.contact_data_offset
            samples = contacts[start:start + header.num_contact_data]
            if any(np.dot(p.impulse, p.normal) > 0 for p in samples):
                return True
    return False


def visible_in_camera(path, pose, local_points, world_to_camera, camera_clip, camera_tangents, camera_position, scene_query):
    """Return whether any sampled surface point is in view and unoccluded."""
    pose = checked_pose(pose)
    local_points = np.asarray(local_points, dtype=float)
    if (local_points.ndim != 2 or local_points.shape[1] != 3 or not len(local_points)
            or not np.isfinite(local_points).all()):
        raise ValueError('Expected finite visibility samples')
    points = pose[:3] + Rotation.from_quat(pose[[4, 5, 6, 3]]).apply(local_points)
    camera_points = np.c_[points, np.ones(len(points))] @ world_to_camera
    depth = -camera_points[:, 2]
    in_frame = ((depth >= camera_clip[0]) & (depth <= camera_clip[1])
                & np.all(np.abs(camera_points[:, :2]) <= depth[:, None]*camera_tangents, axis=1))
    # A cooked convex surface may lie slightly inside the visual surface.
    # Continue through the object instead of stopping just before that collider.
    reach = max(float(np.linalg.norm(np.ptp(local_points, axis=0))), 1e-4)
    for point in points[in_frame]:
        delta = point-camera_position
        distance = float(np.linalg.norm(delta))
        hit = scene_query.raycast_closest(camera_position.tolist(), (delta/distance).tolist(),
                                                distance+reach, True)
        if hit.get('hit') and hit.get('rigidBody') == path:
            return True
    return False
