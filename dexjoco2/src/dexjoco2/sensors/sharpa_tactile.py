"""Bimanual Sharpa TacMap and contact wrench adapter for SceneRuntime.

No Isaac imports until construction. Uses the shipped Sharpa surface maps and
Local-Interval TacMap (TacMap-LI) by default, with original TacMap CPD selectable. Retains
float depth before uint8 quantization.
Depth is computed on read, independently of PhysX contact reports. No
Isaac Lab SensorBase callbacks or global mesh caches bind this Core API world.
"""
from functools import lru_cache
import math
import time
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

SIDES = ('right', 'left')
FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')
from dexjoco2.paths import asset_root
from .tacmap_geometry import build_targets, target_poses, query_depth_mm
from .tactile_method import DEFAULT_TACTILE_METHOD, validate_tactile_method
from dexjoco2.sensors.protocol import ContactReport, TactileObservation, TactileSummary


def _xyz(vector):
    # carb.Float3's sequence iterator is much slower than its scalar accessors.
    # Copy values, not a reference into the expiring PhysX report buffer.
    return (vector.x, vector.y, vector.z)


def tacmap_image(depth_mm):
    """TacMap uint8 image, independently filtered for each pad.

    Input is our float32 millimetre depth (the upstream quantizer takes metres).
    Quantize first, then torchvision GaussianBlur, as in the reference sensor.
    Never modify the stored floating-point depths.
    """
    import torch
    from torchvision.transforms.functional import gaussian_blur
    values = np.asarray(depth_mm, dtype=np.float32)
    if values.ndim < 2 or values.shape[-2] != values.shape[-1] or 240 % values.shape[-1]:
        raise ValueError('TacMap images require square pads at a divisor of 240 pixels')
    if not np.isfinite(values).all():
        raise ValueError('Non-finite tactile depth')
    step = 240 // values.shape[-1]
    kernel = max(1, 9 // step)
    if kernel % 2 == 0:
        kernel += 1  # Gaussian kernels must be odd at reduced resolutions.
    depth = torch.from_numpy(values.copy())
    mask = depth < .5
    depth[mask] /= .005
    depth[~mask] = (depth[~mask] - .5) / .03 + 100
    quantized = depth.clamp(0, 255).to(torch.uint8)
    pads = quantized.reshape(-1, *values.shape[-2:])
    return gaussian_blur(pads, [kernel, kernel], [1.5, 1.5]).numpy().reshape(values.shape)


@lru_cache(maxsize=1)
def _tactile_color_lut():
    from matplotlib import colormaps
    levels = np.arange(256, dtype=np.float32) / 255.0
    colors = (colormaps.get_cmap('inferno')(levels)[..., :3] * 255.0).astype(np.uint8)
    colors[0] = 0
    return colors


def tactile_rgb(depth_mm):
    """Render quantized, filtered depth with fixed Inferno colors; zero is black."""
    return _tactile_color_lut()[tacmap_image(depth_mm)]


def tactile_image_metadata():
    return dict(encoding='tacmap_uint8', units='gray_level', range=[0, 255],
                colormap='inferno', zero_is_black=True, pixel_format='rgb24',
                depth_input_units='mm', quantization='d<0.5: d/0.005; otherwise: (d-0.5)/0.03+100; clamp then uint8',
                blur='Gaussian after quantization; sigma=1.5; kernel=9 at 240px; reflect padding')


def contact_wrench(contacts, friction_anchors, position, quaternion_xyzw, sign, dt):
    """Force ON the pad, about its rigid-link origin, in pad-local coordinates.

    PhysX normal contact and friction-anchor impulses act on collider0; negate
    for collider1. Impulses / actual physics dt are Newtons, moment arms are
    metres. Friction anchors contribute to the wrench, never to haptic force.
    """
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError('Contact dt must be positive and finite')
    samples = (*contacts, *friction_anchors)
    if not samples:
        return np.zeros(6, dtype=np.float32), 0.0
    impulses = np.array([c.impulse for c in samples], dtype=float)
    points = np.array([c.position for c in samples], dtype=float)
    forces = sign * impulses / dt
    force = forces.sum(axis=0)
    torque = np.cross(points - position, forces).sum(axis=0)
    normals = np.array([c.normal for c in contacts], dtype=float).reshape(-1, 3)
    normal_force = np.maximum(np.sum(impulses[:len(contacts)] * normals, axis=1), 0).sum() / dt
    rotation = Rotation.from_quat(quaternion_xyzw).as_matrix()
    wrench = np.concatenate((force @ rotation, torque @ rotation)).astype(np.float32)
    if not np.isfinite(wrench).all() or not math.isfinite(normal_force):
        raise ValueError('Nonfinite PhysX contact data')
    return wrench, float(normal_force)


class SharpaTactile:
    """Ten pads, right/left then thumb/index/middle/ring/pinky.

    read(): tactile (2,5,H,W) float32 mm, finger_wrench (2,5,6) N/Nm,
    haptic_force (2,5) normal contact load in N. No network haptic publishing here.
    contact_report_fresh labels cached loads when PhysX suppresses sleeping
    contacts; true also includes pads without contact. contact_sim_time marks
    wrench evaluation, not necessarily the arrival of new solver samples.
    Separate simulation timestamps expose the two update cadences.
    """
    def __init__(self, runtime, *, resolution_step=1,
                 mesh_prim_paths=None, device='cuda:0', method=DEFAULT_TACTILE_METHOD):
        self.method = validate_tactile_method(method)
        if isinstance(resolution_step, bool) or not isinstance(resolution_step, int) or resolution_step <= 0 or 240 % resolution_step:
            raise ValueError('resolution_step must be a positive divisor of 240')
        import torch
        from omni.physx import get_physx_simulation_interface
        from omni.physx.bindings._physx import ContactEventType
        from pxr import PhysicsSchemaTools, Usd, UsdPhysics, PhysxSchema

        self.runtime, self.device = runtime, device
        self.resolution_step, self.size = resolution_step, 240 // resolution_step
        self._physics = get_physx_simulation_interface()
        self._lost = ContactEventType.CONTACT_LOST
        self._generation, self._closed = -1, False
        self._pairs, self._meshes = {}, {}
        if mesh_prim_paths is None:
            relation = runtime.stage.GetPrimAtPath('/World').GetRelationship('tactile:meshes')
            if not relation:
                raise ValueError('Scene must explicitly declare /World.tactile:meshes')
            mesh_prim_paths = relation.GetTargets()
        self.mesh_prim_paths = tuple(str(path) for path in mesh_prim_paths)
        if len(set(self.mesh_prim_paths)) != len(self.mesh_prim_paths):
            raise ValueError('Duplicate tactile target mesh paths')
        self._slots, self.pad_paths = {}, []
        # Link names are unique within each articulation, unlike the USD root
        # layout; discover them from PhysX instead of guessing /hand paths.
        for side in SIDES:
            for finger in FINGERS:
                name = f'{side}_{finger}_elastomer'
                paths = [p for robot in runtime.robots.values()
                         for p in robot._articulation_view._physics_view.link_paths[0]
                         if p.rsplit('/', 1)[-1] == name]
                if len(paths) != 1:
                    raise ValueError(f'Expected exactly one pad rigid link: {name}')
                self.pad_paths.append(paths[0])
        # Articulated task objects (e.g. a cabinet door) are tactile targets.
        # Only articulations containing Sharpa pads count as robot self-contact.
        self._hand_roots = tuple(root for root in runtime.robots
                                if any(path.startswith(root + '/') for path in self.pad_paths))
        # Runtime already initialized physics. Author reports only in session
        # and rebuild once before Enable; source assets and drives stay intact.
        with Usd.EditContext(runtime.stage, runtime.stage.GetSessionLayer()):
            for slot, path in enumerate(self.pad_paths):
                prim = runtime.stage.GetPrimAtPath(path)
                PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0)
                for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
                    if child.HasAPI(UsdPhysics.CollisionAPI):
                        self._slots[PhysicsSchemaTools.sdfPathToInt(child.GetPath())] = slot
        if set(self._slots.values()) != set(range(10)):
            raise ValueError('Each Sharpa pad must have a physical collider')
        self._points, self._directions = [], []
        for _side in SIDES:
            for finger in FINGERS:
                group = 'TH' if finger == 'thumb' else '4F'
                suffix = '' if finger == 'thumb' else '_origin'
                points = np.load(asset_root() / 'robots/hands/sharpa_wave_right_with_flange/tactilesensor_map' / f'tactileSensor_map_{group}_point{suffix}.npy')[::resolution_step, ::resolution_step]
                normals = np.load(asset_root() / 'robots/hands/sharpa_wave_right_with_flange/tactilesensor_map' / f'tactileSensor_map_{group}_normal{suffix}.npy')[::resolution_step, ::resolution_step]
                if points.shape != (self.size, self.size, 3) or normals.shape != points.shape or not (
                        np.isfinite(points).all() and np.isfinite(normals).all()):
                    raise ValueError(f'Invalid Sharpa surface map: {group}')
                directions = -normals / np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-12)
                self._points.append(points.reshape(-1, 3) * 0.001)
                self._directions.append(directions.reshape(-1, 3))
        self._points = torch.tensor(np.stack(self._points), dtype=torch.float32, device=device)
        self._directions = torch.tensor(np.stack(self._directions), dtype=torch.float32, device=device)
        from .tacmap_li import depth_parameters
        self.metadata: dict[str, object] = dict(sides=SIDES, fingers=FINGERS, pad_paths=tuple(self.pad_paths),
                             resolution=(self.size, self.size), tactile_unit='mm',
                             wrench_frame='elastomer rigid-link local axes',
                             wrench_origin='elastomer rigid-link origin',
                             wrench_components=('Fx', 'Fy', 'Fz', 'Tx', 'Ty', 'Tz'),
                             wrench_units=('N', 'N', 'N', 'N*m', 'N*m', 'N*m'),
                             update_period=0.0, update_mode='on_read',
                             method=self.method,
                             depth_parameters=(dict(max_distance_mm=15., cpd_max_distance_mm=500., cpd_offset_mm=-.1)
                                               if self.method == 'tacmap' else
                                               depth_parameters()),
                             max_depth_mm=15.0,
                             query_geometry='usd_mesh', mesh_prim_paths=list(self.mesh_prim_paths),
                             self_contact_tactile=False, self_contact_wrench=True)
        if self.method == 'tacmap_li':
            from .finger_bounds import load_finger_limits
            limits, bounds = load_finger_limits(self.pad_paths, self.resolution_step)
            self._limits = torch.tensor(limits, dtype=torch.float32, device=self.device)
            self.metadata['finger_bounds'] = bounds
        from dexjoco2.randomization.recipes import preserve_layout
        with preserve_layout(runtime):
            runtime.reset()
        self.sync()
        # Compile the official raycaster before teleoperation starts.
        self._ensure_depth()

    def _warm_meshes(self):
        self._meshes.update(build_targets(self.runtime, self.mesh_prim_paths,
                                         self._hand_roots, self.device,
                                         support_intervals=self.method == 'tacmap_li'))
        self.metadata['topology_warnings'] = [message for entry in self._meshes.values()
                                              for message in entry['topology_warnings']]
        self.metadata['topology_report'] = [entry['topology_report'] for entry in self._meshes.values()
                                            if self.method == 'tacmap_li']
        self._interval_query = None
        if self.method == 'tacmap_li':
            from .tacmap_li import IntervalQuery
            self._interval_query = IntervalQuery(self._meshes.values(), self.device)
        self._interval_warning_emitted = False

    def sync(self) -> None:
        if self._closed:
            raise RuntimeError('Sharpa tactile adapter is closed')
        if self.runtime.world.is_stopped():
            if self._generation != -1:
                self._generation = -1
                self._clear()
                self._meshes.clear()
                self._interval_query = None
        elif self._generation != self.runtime.reset_generation:
            self._links = []
            for path in self.pad_paths:
                robot = next(r for root, r in self.runtime.robots.items() if path.startswith(root + '/'))
                index = robot._articulation_view.get_body_index(path.rsplit('/', 1)[-1])
                self._links.append((robot, index))
            self._clear()
            # Reset may change original geometry, scale, static transforms and
            # native body bindings. Rebuild all target meshes before reading.
            self._meshes.clear()
            started = time.perf_counter()
            self._warm_meshes()
            print(f'TACTILE_WARMUP bodies={len(self._meshes)} '
                  f'seconds={time.perf_counter() - started:.3f} '
                  f'generation={self.runtime.reset_generation}', flush=True)
            self._generation = self.runtime.reset_generation
            # The getter requests friction-anchor reporting for subsequent
            # steps. Prime before stepping; mixing the ordinary getter into
            # this loop disables anchors again in the installed PhysX build.
            self._physics.get_full_contact_report()

    def _clear(self):
        self._pairs.clear()
        self._depth = np.zeros((2, 5, self.size, self.size), dtype=np.float32)
        self._wrench = np.zeros((2, 5, 6), dtype=np.float32)
        self._normal = np.zeros((2, 5), dtype=np.float32)
        self._fresh = np.ones((2, 5), dtype=bool)
        self._depth_time = self._force_time = float(self.runtime.world.current_time)
        self._depth_valid = False

    def _poses(self):
        # Read each articulation once, rather than issuing ten tensor queries.
        transforms = {id(r): np.asarray(r._articulation_view._physics_view.get_link_transforms()[0])
                      for r in self.runtime.robots.values()}
        return np.stack([transforms[id(robot)][link] for robot, link in self._links])

    def update(self, report: ContactReport | None = None) -> None:
        """Read immediately after a physics step, before the next Kit update."""
        self.sync()
        if self.runtime.world.is_stopped():
            return
        now, dt = float(self.runtime.world.current_time), self.runtime.world.get_physics_dt()
        headers, contacts, friction = self._physics.get_full_contact_report() if report is None else report
        poses = self._poses()
        for header in headers:
            for collider, other, sign in ((header.collider0, header.collider1, 1), (header.collider1, header.collider0, -1)):
                slot = self._slots.get(collider)
                if slot is None:
                    continue
                key = (slot, other)
                if header.type == self._lost:
                    self._pairs.pop(key, None)
                    continue
                if not header.num_contact_data and key in self._pairs:
                    # A pair notification without solver samples is not a new
                    # zero load; retain and label the last reported measurement.
                    continue
                cs = contacts[header.contact_data_offset:header.contact_data_offset + header.num_contact_data]
                fs = friction[header.friction_anchors_offset:header.friction_anchors_offset + header.num_friction_anchors_data]
                cs = [SimpleNamespace(impulse=_xyz(c.impulse), position=_xyz(c.position), normal=_xyz(c.normal)) for c in cs]
                fs = [SimpleNamespace(impulse=_xyz(c.impulse), position=_xyz(c.position)) for c in fs]
                self._pairs[key] = (cs, fs, sign, now if cs else -math.inf)
        self._wrench.fill(0)
        self._normal.fill(0)
        self._fresh.fill(True)
        for (slot, _other), (cs, fs, sign, stamp) in self._pairs.items():
            wrench, normal = contact_wrench(cs, fs, poses[slot, :3], poses[slot, 3:], sign, dt)
            self._wrench.reshape(10, 6)[slot] += wrench
            self._normal.reshape(10)[slot] += normal
            self._fresh.reshape(10)[slot] &= stamp == now
        self._force_time = now

    def _capture_depth(self, poses):
        import torch
        from isaaclab.utils.math import quat_apply
        self._depth.fill(0)
        if not self._meshes:
            return
        positions = torch.as_tensor(poses[:, :3], dtype=torch.float32, device=self.device)
        quaternions = torch.as_tensor(poses[:, [6, 3, 4, 5]], dtype=torch.float32, device=self.device)
        orientations = quaternions[:, None, :].expand(-1, self.size ** 2, -1)
        starts = quat_apply(orientations, self._points) + positions[:, None, :]
        directions = quat_apply(orientations, self._directions)
        entries = list(self._meshes.values())
        target_positions, target_orientations = target_poses(entries)
        if self.method == 'tacmap':
            mm = query_depth_mm(starts, directions, entries, target_positions, target_orientations)
        else:
            mm, exhausted = self._interval_query.query(starts, directions, self._limits,
                                                       target_positions, target_orientations)
            if not self._interval_warning_emitted and bool(exhausted.any()):
                import warnings
                warnings.warn('TacMap-LI query exhausted its surface-hit budget; '
                              'affected depths are partial and may be unreliable.', UserWarning, stacklevel=2)
                self._interval_warning_emitted = True
        self._depth[:] = mm.cpu().numpy().reshape(self._depth.shape)

    def _ensure_depth(self):
        # Like SensorBase(update_period=0): time passing makes data outdated;
        # reading computes it once. A second read while paused reuses the result.
        now = float(self.runtime.world.current_time)
        if not self.runtime.world.is_stopped() and (not self._depth_valid or now != self._depth_time):
            self._capture_depth(self._poses())
            self._depth_time, self._depth_valid = now, True

    def feedback_forces(self) -> np.ndarray:
        """Small per-finger force snapshot for the 50 Hz SDK sender."""
        return self._normal.copy()

    def read(self) -> TactileObservation:
        self.sync()
        self._ensure_depth()
        return dict(tactile=self._depth.copy(), finger_wrench=self._wrench.copy(),
                    haptic_force=self.feedback_forces(),
                    contact_report_fresh=self._fresh.copy(),
                    tactile_sim_time=self._depth_time, contact_sim_time=self._force_time)

    def summary(self) -> TactileSummary:
        """Cached display summary; polling the UI does not request a depth frame."""
        return dict(max_depth_mm=self._depth.max(axis=(2, 3)).copy(),
                    normal_force_n=self._normal.copy(),
                    contact_report_fresh=self._fresh.copy())

    def close(self) -> None:
        self._pairs.clear()
        self._meshes.clear()
        self._interval_query = None
        self._closed = True
