"""Resolve and author the camera poses and calibration declared in cameras.toml.

USD opinions are applied to the session layer at scene load, before task logic.
The asset sync tool uses the same authoring functions for static USD defaults.
Imports of USD stay inside functions so CLI configuration does not require Kit.
"""
import math
import tomllib
from dataclasses import dataclass
from pathlib import Path


with Path(__file__).with_name('cameras.toml').open('rb') as stream:
    CAMERA_CONFIG = tomllib.load(stream)

EGO_CAMERA_PATH = '/World/Cameras/ego'
DEFAULT_CAMERA_WIDTH, DEFAULT_CAMERA_HEIGHT = CAMERA_CONFIG['resolution']
DEFAULT_REPLAY_RESOLUTION, DEFAULT_ASPECT_RATIO = '480p', '4:3'
REPLAY_RESOLUTIONS = ('2160p', '1080p', '720p', '480p')
ASPECT_RATIOS = ('4:3', '16:9', '16:10', '3:2', '1:1', '9:16', '21:9')


@dataclass(frozen=True)
class EgoMount:
    height_m: float  # Ground is world Z=0 in the task scenes.
    pitch_down_deg: float
    yaw_right_deg: float
    back_m: float


@dataclass(frozen=True)
class TaskCameras:
    ego: EgoMount
    wrists: dict
    intrinsics: dict


def resolve_task_cameras(config):
    """Index tasks once, merging per-camera exceptions into their group's defaults."""
    result = {}
    for posture, modes in config['defaults'].items():
        for mode, defaults in modes.items():
            for group in ({'tasks': defaults['tasks']}, *defaults.get('overrides', [])):
                unknown = (defaults.keys() | group.keys()) - {'tasks', 'overrides', 'ego', 'wrist_left', 'wrist_right', 'intrinsics'}
                if unknown:
                    raise ValueError(f'Unknown camera settings in {posture}/{mode}: {sorted(unknown)}')
                ego = EgoMount(**(defaults['ego'] | group.get('ego', {})))
                if not all(math.isfinite(value) for value in vars(ego).values()):
                    raise ValueError(f'{posture}/{mode}: expected finite ego camera parameters')
                lenses = config['default_intrinsics'] | defaults.get('intrinsics', {}) | group.get('intrinsics', {})
                if set(lenses) != {'ego', 'wrist_right', 'wrist_left'} or not set(lenses.values()) <= config['intrinsics'].keys():
                    raise ValueError(f'{posture}/{mode}: unknown camera role or intrinsics')
                settings = defaults | group
                wrists = {s: settings.get(f'wrist_{s}', config['robot_wrist']) for s in ('right', 'left')}
                if not set(wrists.values()) <= config['wrist_mounts'].keys():
                    raise ValueError(f'{posture}/{mode}: unknown wrist mount')
                cameras = TaskCameras(ego, wrists, lenses)
                for task in group['tasks']:
                    if task in result:
                        raise ValueError(f'Duplicate camera configuration for {task}')
                    result[task] = cameras
    return result


TASK_CAMERAS = resolve_task_cameras(CAMERA_CONFIG)


def wrist_camera_in_flange(side, mount_name):
    """Get a named USD camera pose in the requested hand flange."""
    import numpy as np
    from dexjoco2.simulation.camera_calibration import checked_matrix
    right = checked_matrix(CAMERA_CONFIG['wrist_mounts'][mount_name], mount_name)
    if side == 'left':
        return np.diag([1, -1, 1, 1]) @ right @ np.diag([-1, 1, 1, 1])
    if side != 'right':
        raise ValueError(f'Unknown hand side: {side!r}')
    return right


def set_camera_world_matrix(camera, matrix):
    """Set an absolute USD camera pose, including under a transformed parent."""
    import numpy as np
    from pxr import Gf, UsdGeom
    parent = np.asarray(UsdGeom.Xformable(camera.GetPrim().GetParent())
                        .ComputeLocalToWorldTransform(0)).T
    local = np.linalg.inv(parent) @ np.asarray(matrix)
    camera.MakeMatrixXform().Set(Gf.Matrix4d(local.T.tolist()))


def fixed_joint_parent_from_child(joint):
    """Return the body1 pose in body0 coordinates from USD's two joint frames."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    frames = []
    for pos, rot in ((joint.GetLocalPos0Attr(), joint.GetLocalRot0Attr()),
                     (joint.GetLocalPos1Attr(), joint.GetLocalRot1Attr())):
        q = rot.Get()
        frame = np.eye(4)
        frame[:3, :3] = Rotation.from_quat([*q.GetImaginary(), q.GetReal()]).as_matrix()
        frame[:3, 3] = pos.Get()
        frames.append(frame)
    return frames[0] @ np.linalg.inv(frames[1])


def author_wrist_cameras(stage, *, sides=('right', 'left'), resolution=None, cameras=None):
    """Author canonical wrist cameras into the current edit target, also offline."""
    from pxr import Gf, UsdGeom, UsdPhysics

    width, height = resolution or (DEFAULT_CAMERA_WIDTH, DEFAULT_CAMERA_HEIGHT)
    joints = [UsdPhysics.FixedJoint(p) for p in stage.Traverse()
              if p.GetName() == 'sharpa_mount_joint' and p.IsA(UsdPhysics.FixedJoint)]
    paths = {}
    for side in sides:
        matches = [j for j in joints if len(j.GetBody1Rel().GetTargets()) == 1
                   and j.GetBody1Rel().GetTargets()[0].name == f'{side}_hand_flange']
        if len(matches) != 1 or len(matches[0].GetBody0Rel().GetTargets()) != 1:
            raise ValueError(f'{side}: expected one panda_link7 to Sharpa flange fixed mount')
        joint = matches[0]
        parent = joint.GetBody0Rel().GetTargets()[0]
        if parent.name != 'panda_link7':
            raise ValueError(f'{side}: wrist camera parent must be panda_link7')
        mount = CAMERA_CONFIG['robot_wrist'] if cameras is None else cameras.wrists[side]
        local = fixed_joint_parent_from_child(joint) @ wrist_camera_in_flange(side, mount)
        path = str(parent.AppendChild('CollectionCamera'))
        camera = UsdGeom.Camera.Define(stage, path)
        camera.MakeMatrixXform().Set(Gf.Matrix4d(local.T.tolist()))
        camera.CreateClippingRangeAttr(Gf.Vec2f(*CAMERA_CONFIG['clipping_range_m']))
        configure_camera(camera, width, height, f'wrist_{side}', cameras)
        paths[f'wrist_{side}'] = path
    return paths


def author_scene_cameras(stage, task_spec, *, resolution=None, ego_world_matrix=None):
    """Author task ego and wrist defaults into the current edit target.

    Runtime uses the session layer; the asset sync tool persists the same values.
    Free navigation cameras are managed separately by the viewer.
    """
    import numpy as np
    from pxr import Gf, UsdGeom

    width, height = resolution or (DEFAULT_CAMERA_WIDTH, DEFAULT_CAMERA_HEIGHT)
    cache = UsdGeom.XformCache()
    bases = [np.asarray(cache.GetLocalToWorldTransform(p)).T for p in stage.Traverse()
             if p.GetName() == 'panda_link0' and p.GetPath().HasPrefix('/World/Robot')]
    if len(bases) != 2:
        raise ValueError('Task cameras require two panda_link0 robot bases')
    forward = bases[0][:3, 0].copy()
    if (abs(forward[2]) > 1e-6 or not np.isclose(np.linalg.norm(forward), 1)
            or not np.allclose(bases[1][:3, 0], forward, atol=1e-6)):
        raise ValueError('Ego camera requires parallel horizontal robot bases')
    forward[2] = 0
    forward /= np.linalg.norm(forward)
    cameras = TASK_CAMERAS[task_spec.name]
    mount = cameras.ego
    up = np.array([0., 0., 1.])
    pitch, yaw = np.radians([mount.pitch_down_deg, mount.yaw_right_deg])
    optical = np.cos(pitch) * (np.cos(yaw) * forward + np.sin(yaw) * np.cross(forward, up)) - np.sin(pitch) * up
    right = np.cross(optical, up)
    right /= np.linalg.norm(right)
    world = np.eye(4)
    world[:3, :3] = np.column_stack((right, np.cross(right, optical), -optical))
    world[:3, 3] = np.mean([m[:3, 3] for m in bases], axis=0) - mount.back_m * forward
    world[2, 3] = mount.height_m
    camera = UsdGeom.Camera.Define(stage, EGO_CAMERA_PATH)
    set_camera_world_matrix(camera, world if ego_world_matrix is None else ego_world_matrix)
    camera.CreateClippingRangeAttr(Gf.Vec2f(*CAMERA_CONFIG['clipping_range_m']))
    configure_camera(camera, width, height, 'ego', cameras)
    wrists = author_wrist_cameras(stage, resolution=(width, height), cameras=cameras)
    return {'ego': EGO_CAMERA_PATH, **wrists}


def initialize_scene_cameras(stage, task_spec, *, resolution=None, ego_world_matrix=None):
    """Apply shared mounts in the session layer before physics and task caches."""
    from pxr import Usd

    with Usd.EditContext(stage, stage.GetSessionLayer()):
        return author_scene_cameras(stage, task_spec, resolution=resolution,
                                    ego_world_matrix=ego_world_matrix)


def configure_camera_outputs(stage, paths, width, height, task_spec):
    """Update output calibration without moving any camera or resetting mounts."""
    from pxr import Usd, UsdGeom
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for name, path in paths.items():
            camera = UsdGeom.Camera(stage.GetPrimAtPath(path))
            if not camera:
                raise ValueError(f'Missing managed camera: {path}')
            configure_camera(camera, width, height, name, TASK_CAMERAS[task_spec.name] if task_spec else None)


def replay_dimensions(args, source_resolution=None):
    """Resolve presets or an explicit width/height pair; H.264 needs even sizes."""
    width, height = args.camera_width, args.camera_height
    resolution = getattr(args, 'resolution', None)
    aspect_ratio = getattr(args, 'aspect_ratio', None)
    if width is not None or height is not None:
        if width is None or height is None:
            raise ValueError('--camera-width and --camera-height must be supplied together')
        if resolution is not None or aspect_ratio is not None:
            raise ValueError('Explicit camera dimensions cannot be combined with --resolution or --aspect-ratio')
    else:
        source_width, source_height = source_resolution or (DEFAULT_CAMERA_WIDTH, DEFAULT_CAMERA_HEIGHT)
        height = int(resolution[:-1]) if resolution else source_height
        numerator, denominator = map(int, aspect_ratio.split(':')) if aspect_ratio else (source_width, source_height)
        # Round to the nearest even width, keeping the requested vertical size.
        width = 2 * math.floor(height * numerator / denominator / 2 + .5)
    if any(n < 16 or n % 2 for n in (width, height)):
        raise ValueError('Camera dimensions must be even and at least 16')
    return width, height


def configure_camera(camera, width, height, role, cameras):
    """Apply the selected lens, preserving vertical FOV at any output aspect ratio."""
    names = CAMERA_CONFIG['default_intrinsics'] if cameras is None else cameras.intrinsics
    lens = CAMERA_CONFIG['intrinsics'][names[role]]
    aperture = CAMERA_CONFIG['vertical_aperture']
    if 'vertical_fov_deg' in lens:
        fov = lens['vertical_fov_deg']
        if not 0 < fov < 180:
            raise ValueError(f'{role}: vertical FOV must be between 0 and 180 degrees')
        focal = aperture / (2 * math.tan(math.radians(fov / 2)))
        horizontal_aperture = aperture * width / height
        offset_x = offset_y = 0.
    else:
        fx, fy, cx, cy = (lens[key] for key in ('fx', 'fy', 'cx', 'cy'))
        if min(fx, fy) <= 0 or not all(map(math.isfinite, (fx, fy, cx, cy))):
            raise ValueError(f'{role}: invalid pinhole intrinsics')
        ref_w, ref_h = CAMERA_CONFIG['resolution']
        focal = aperture * fy / ref_h
        horizontal_aperture = focal * width / (fx * height / ref_h)
        offset_x = (ref_w / 2 - cx) * focal / fx
        offset_y = (cy - ref_h / 2) * focal / fy
    camera.CreateProjectionAttr('perspective')
    camera.CreateFocalLengthAttr(focal)
    camera.CreateVerticalApertureAttr(aperture)
    camera.CreateHorizontalApertureAttr(horizontal_aperture)
    camera.CreateHorizontalApertureOffsetAttr(offset_x)
    camera.CreateVerticalApertureOffsetAttr(offset_y)
    camera.CreateFStopAttr(0)
    camera.CreateFocusDistanceAttr(0)
