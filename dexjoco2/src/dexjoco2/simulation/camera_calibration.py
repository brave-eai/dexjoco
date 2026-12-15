"""Complete pinhole calibration snapshots, explicit resizing and USD application."""
from copy import deepcopy
import math

import numpy as np

CAMERA_NAMES = ('ego', 'wrist_right', 'wrist_left')
OPTICAL_ATTRIBUTES = {
    'focal_length': 'FocalLength',
    'horizontal_aperture': 'HorizontalAperture',
    'vertical_aperture': 'VerticalAperture',
    'horizontal_aperture_offset': 'HorizontalApertureOffset',
    'vertical_aperture_offset': 'VerticalApertureOffset',
    'clipping_range': 'ClippingRange',
    'f_stop': 'FStop',
    'focus_distance': 'FocusDistance',
}


def camera_world_transforms(wrist_poses, robot_frames, cameras):
    """USD camera matrices from measured wrists; supports (..., 2, 7) poses.

    Camera optics are validated separately. Mounts come from this episode,
    never from the offline robot profile or the current simulator.
    """
    from dexjoco2.robots.panda_sharpa import SIDES, WristFrame, pose7_to_matrix, validate_robot_frames
    validate_robot_frames(robot_frames)
    poses = np.asarray(wrist_poses)
    if poses.shape[-2:] != (2, 7):
        raise ValueError('Camera reconstruction requires right/left wrist poses (..., 2, 7)')
    wrists = pose7_to_matrix(poses)
    ego = checked_matrix(cameras['ego']['local_to_world'], 'ego.local_to_world')
    world = {'ego': np.broadcast_to(ego, (*poses.shape[:-2], 4, 4))}
    for index, side in enumerate(SIDES):
        name = f'wrist_{side}'
        mount = checked_matrix(cameras[name]['local_to_parent'], f'{name}.local_to_parent')
        frame = WristFrame(robot_frames['sides'][side]['link7_to_canonical_wrist'])
        world[name] = wrists[..., index, :, :] @ frame.wrist_to_camera(mount)
    return world


def checked_matrix(value, name):
    matrix = np.asarray(value, dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5, rtol=0)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1, atol=1e-5, rtol=0)):
        raise ValueError(f'{name}: expected a rigid 4x4 camera transform')
    return matrix


def checked_resolution(value):
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(type(n) is not int or n < 16 or n % 2 for n in value)):
        raise ValueError('Camera resolution must contain even integer width/height >= 16')
    return tuple(value)


def intrinsic_matrix(camera, resolution):
    width, height = resolution
    focal = camera['focal_length']
    fx = width * focal / camera['horizontal_aperture']
    fy = height * focal / camera['vertical_aperture']
    # USD uses x-right/y-up/-z-forward; image pixels use x-right/y-down.
    cx = width / 2 - camera['horizontal_aperture_offset'] * fx / focal
    cy = height / 2 + camera['vertical_aperture_offset'] * fy / focal
    return np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])


def capture_configuration(stage, paths, resolution):
    from pxr import UsdGeom
    snapshot = {}
    for name in CAMERA_NAMES:
        camera = UsdGeom.Camera(stage.GetPrimAtPath(paths[name]))
        row = {key: getattr(camera, f'Get{attr}Attr')().Get() for key, attr in OPTICAL_ATTRIBUTES.items()}
        row['clipping_range'] = list(row['clipping_range'])
        row.update(projection=str(camera.GetProjectionAttr().Get()),
                   parent=str(camera.GetPrim().GetParent().GetPath()),
                   local_to_parent=np.asarray(camera.GetLocalTransformation()).T.tolist(),
                   local_to_world=np.asarray(camera.ComputeLocalToWorldTransform(0)).T.tolist())
        row['intrinsic_matrix'] = intrinsic_matrix(row, resolution).tolist()
        row['vertical_fov_deg'] = math.degrees(2 * math.atan(row['vertical_aperture'] / (2 * row['focal_length'])))
        snapshot[name] = row
    return dict(resolution=list(resolution), cameras=snapshot)


def validate_configuration(configuration):
    """Reject incomplete snapshots; never fill missing calibration from current defaults."""
    if not isinstance(configuration, dict):
        raise ValueError('Recorded cameras require a complete camera_configuration mapping')
    resolution = checked_resolution(configuration.get('resolution'))
    cameras = configuration.get('cameras', {})
    if not isinstance(cameras, dict) or set(cameras) != set(CAMERA_NAMES):
        raise ValueError('Recorded cameras require ego, wrist_right and wrist_left calibration')
    for name, row in cameras.items():
        if not isinstance(row, dict):
            raise ValueError(f'{name}: expected a camera calibration mapping')
        missing = (set(OPTICAL_ATTRIBUTES) | {'projection', 'parent', 'local_to_parent',
                   'local_to_world', 'intrinsic_matrix'}) - row.keys()
        if missing:
            raise ValueError(f'{name}: missing recorded camera fields: {sorted(missing)}')
        if row['projection'] != 'perspective':
            raise ValueError(f'{name}: only perspective pinhole cameras are supported')
        if not isinstance(row['parent'], str) or not row['parent'].startswith('/'):
            raise ValueError(f'{name}: invalid recorded camera parent')
        if name != 'ego' and row['parent'].rsplit('/', 1)[-1] != 'panda_link7':
            raise ValueError(f'{name}: recorded mount must be relative to panda_link7')
        for key in OPTICAL_ATTRIBUTES.keys() - {'clipping_range'}:
            if not isinstance(row[key], (int, float)) or not math.isfinite(row[key]):
                raise ValueError(f'{name}: invalid {key}')
        if any(row[key] <= 0 for key in ('focal_length', 'horizontal_aperture', 'vertical_aperture')):
            raise ValueError(f'{name}: focal length and apertures must be positive')
        if row['f_stop'] < 0 or row['focus_distance'] < 0:
            raise ValueError(f'{name}: invalid focus settings')
        clip = np.asarray(row['clipping_range'], dtype=float)
        if clip.shape != (2,) or not np.isfinite(clip).all() or not 0 < clip[0] < clip[1]:
            raise ValueError(f'{name}: invalid clipping_range')
        for field in ('local_to_parent', 'local_to_world'):
            checked_matrix(row[field], f'{name}.{field}')
        k = np.asarray(row['intrinsic_matrix'], dtype=float)
        if k.shape != (3, 3) or not np.allclose(k, intrinsic_matrix(row, resolution), rtol=1e-6, atol=1e-6):
            raise ValueError(f'{name}: intrinsic_matrix disagrees with recorded optics')
    return deepcopy(configuration)


def resize_configuration(configuration, resolution, fit='expand'):
    """Scale calibration; aspect changes expand the view unless crop is requested."""
    result = validate_configuration(configuration)
    old_width, old_height = result['resolution']
    width, height = checked_resolution(list(resolution))
    if fit is None:
        fit = 'expand'
    if fit not in ('crop', 'expand'):
        raise ValueError(f'Unknown camera fit policy: {fit}')
    same_aspect = width * old_height == height * old_width
    if (width, height) == (old_width, old_height):
        return result
    scale = ((height / old_height) if same_aspect else
             (max if fit == 'crop' else min)(width / old_width, height / old_height))
    for row in result['cameras'].values():
        k = np.asarray(row['intrinsic_matrix'], dtype=float)
        fx, fy = k[0, 0] * scale, k[1, 1] * scale
        cx = (k[0, 2] - old_width / 2) * scale + width / 2
        cy = (k[1, 2] - old_height / 2) * scale + height / 2
        focal = row['focal_length']
        row.update(horizontal_aperture=width * focal / fx, vertical_aperture=height * focal / fy,
                   horizontal_aperture_offset=(width / 2 - cx) * focal / fx,
                   vertical_aperture_offset=(cy - height / 2) * focal / fy)
        row['intrinsic_matrix'] = intrinsic_matrix(row, resolution).tolist()
        row['vertical_fov_deg'] = math.degrees(2 * math.atan(row['vertical_aperture'] / (2 * focal)))
    result['resolution'] = [width, height]
    return result


def apply_configuration(stage, paths, configuration):
    from pxr import Gf, Usd, UsdGeom
    from dexjoco2.simulation.camera_config import set_camera_world_matrix
    configuration = validate_configuration(configuration)
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for name in CAMERA_NAMES:
            row = configuration['cameras'][name]
            camera = UsdGeom.Camera.Define(stage, paths[name])
            if name == 'ego':
                set_camera_world_matrix(camera, row['local_to_world'])
            else:
                parent = str(camera.GetPrim().GetParent().GetPath())
                if parent != row['parent']:
                    raise ValueError(f'{name}: camera parent differs: {parent} != {row["parent"]}')
                camera.MakeMatrixXform().Set(Gf.Matrix4d(np.asarray(row['local_to_parent']).T.tolist()))
            camera.CreateProjectionAttr(row['projection'])
            for key, attr in OPTICAL_ATTRIBUTES.items():
                value = Gf.Vec2f(*row[key]) if key == 'clipping_range' else row[key]
                getattr(camera, f'Create{attr}Attr')(value)
