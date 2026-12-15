"""Task geometry and pose calculations."""

import math
import numpy as np


def rotation(q):
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q)
    w,x,y,z = q
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])



def tip_reference_points(config, pipettor_pose):
    """Outlet and opposite-end center of the 52 mm disposable tip, world frame."""
    pose = np.asarray(pipettor_pose, dtype=float)
    return pose[:3], pose[:3] + rotation(pose[3:]) @ np.array([0., 0., config.tip_length_m])


def sample_geometry(config, pipettor_pose, beaker_pose, beaker_b_pose):
    """Two reference points; cup-local regions and world-vertical TOOL angle.

    No cup-tilt gate, outer-envelope calculation, or physical ray query. Liquid
    planes remain attached to cups; this task does not simulate moving fluid.
    """
    tip, upper = tip_reference_points(config, pipettor_pose)
    a_pose, b_pose = np.asarray(beaker_pose), np.asarray(beaker_b_pose)
    a_rotation, b_rotation = rotation(a_pose[3:]), rotation(b_pose[3:])
    a = a_rotation.T @ (tip-a_pose[:3])
    a_upper = a_rotation.T @ (upper-a_pose[:3])
    b = b_rotation.T @ (tip-b_pose[:3])
    upright = rotation(np.asarray(pipettor_pose)[3:])[2, 2] >= math.cos(math.radians(config.maximum_tilt_degrees))-1e-12
    inside_a = np.linalg.norm(a[:2]) < config.beaker_inner_radius-config.wall_clearance_m
    inside_b = np.linalg.norm(b[:2]) < config.beaker_b_inner_radius-config.wall_clearance_m
    def source_liquid(point):
        return (np.linalg.norm(point[:2]) < config.beaker_inner_radius
                and config.beaker_bottom_z < point[2] <= config.beaker_surface_z)
    source_contact = source_liquid(a)
    submerged = source_contact and source_liquid(a_upper)
    receiver_contact = (np.linalg.norm(b[:2]) < config.beaker_b_inner_radius
                        and config.beaker_bottom_z < b[2] <= config.beaker_b_surface_z)
    aspiration = (upright and inside_a and not submerged
                  and config.beaker_bottom_z+config.bottom_clearance_m < a[2] <= config.beaker_surface_z)
    dispense = (upright and inside_b
                and config.beaker_b_surface_z < b[2] < config.beaker_b_rim_z)
    return dict(aspiration_valid=bool(aspiration), dispense_valid=bool(dispense),
                source_contact=bool(source_contact), source_fully_submerged=bool(submerged),
                receiver_contact=bool(receiver_contact),
                stream_distance_m=max(0., float(b[2]-config.beaker_b_surface_z)) if dispense else 0.)
