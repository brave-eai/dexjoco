"""Read and validate complete single-target episodes before launching Isaac."""
from pathlib import Path
import numpy as np

from dexjoco2.control.actions import ACTION_SIZE, step_ratio
from dexjoco2.randomization.recipes import validate_reset_recipe
from dexjoco2.simulation.state import simulation_configuration
from .outcome import validate_identity, outcome_flags, EpisodeEnding
from .schema import training_metadata, episode_schema, validate_final_fields, action_timing, validate_semantic_metadata
from .layout import EpisodeFields, validate_feature_metadata
from dexjoco2_common.timing import validate_sensor_timing, validate_simulation_times
from .metadata import METADATA_REFERENCE, read_metadata
from .initialization import read_initialization, validate_prelude, iter_prelude
from .integrity import validate_storage
from .video import validate_videos


def _published_episode(path):
    return (path.is_dir() and not path.parent.name.startswith('.')
            and not path.parent.name.endswith('.partial')
            and (path.parent / 'metadata.json').is_file())


def episode_paths(source):
    source = Path(source).expanduser().resolve()
    directory = source.parent if source.name == 'episode.zarr' else source
    if (source.name == 'episode.zarr' or (directory / 'episode.zarr').exists()
            or (directory / 'metadata.json').exists()
            or directory.name.startswith('.') or directory.name.endswith('.partial')):
        path = directory / 'episode.zarr'
        if not _published_episode(path):
            raise ValueError(f'Incomplete or unpublished episode: {directory}')
        return [path]
    paths = sorted(path for path in source.glob('*/episode.zarr') if _published_episode(path))
    if not paths:
        raise ValueError(f'No episodes found: {source}')
    return paths


def latest_episode_path(directory):
    """Select the most recently saved, published episode; normal validation follows."""
    directory = Path(directory).resolve()
    candidates = [path for path in directory.glob('*/episode.zarr') if _published_episode(path)]
    if not candidates:
        raise ValueError(f'No complete episodes found in {directory}; collect a demo or specify --input')
    return max(candidates, key=lambda path: (path.parent.stat().st_mtime_ns, path.parent.name))


class ReplayEpisode:
    """Validate stored arrays and declared videos before starting rendering."""
    def __init__(self, path, task, *, task_fields, comparison_fields):
        import zarr
        self.path = Path(path).resolve()
        self.root = zarr.open_group(str(self.path), mode='r')
        if dict(self.root.attrs) != {'metadata_file': METADATA_REFERENCE}:
            raise ValueError('Episode Zarr attrs must contain only the metadata_file reference')
        self.metadata = read_metadata(self.path)
        self.diagnostic_warnings = []
        self.configuration_differences = {}
        validate_identity(self.metadata)
        self.active_sides = validate_semantic_metadata(self.metadata)
        if self.metadata.get('task_name') != task:
            raise ValueError(f'{self.path}: task_name does not match --task {task}')
        if self.metadata.get('quaternion_order') != 'wxyz':
            raise ValueError('Replay expects wxyz quaternions')
        # These describe how to interpret the action numbers, not controller
        # tuning. Never silently execute an unspecified frame or joint order.
        expected_layout = training_metadata()
        for name in ('action_pose_frame', 'wrist_frame', 'wrist_definition', 'hands',
                     'robot_joint_names', 'hand_joint_names', 'hand_slot_ids'):
            if self.metadata.get(name) != expected_layout[name]:
                raise ValueError(f'Missing or invalid action layout: {name}')
        from dexjoco2.robots.panda_sharpa import validate_robot_frames
        validate_robot_frames(self.metadata.get('robot_frames'))
        if {'truncated', 'done'} & self.metadata.keys():
            raise ValueError('done/truncated are derived from frames and end_reason')
        self.schema = episode_schema(self.metadata, task_fields=task_fields, comparison_fields=comparison_fields)
        self.reset_recipe = self.metadata.get('reset_recipe')
        validate_reset_recipe(self.reset_recipe)
        validate_storage(self.root)
        self.data = EpisodeFields(self.root, schema=self.schema)
        validate_feature_metadata(self.metadata, self.data, self.schema)
        self.action = np.asarray(self.data['action'][:], dtype=np.float64)
        self.frames = len(self.action)
        if self.frames < 1 or self.action.shape != (self.frames, ACTION_SIZE):
            raise ValueError('Expected action shape (T,58) with at least one transition')
        self.physics_hz, self.fps = float(self.metadata['physics_hz']), float(self.metadata['data_fps'])
        self.cycle_steps = step_ratio(self.physics_hz, self.fps)
        if any(not array.shape or array.shape[0] != self.frames for _, array in self.data.arrays()):
            raise ValueError('Episode fields have inconsistent transition counts')
        validate_sensor_timing(self.data, self.metadata)
        if self.metadata.get('frames') != self.frames:
            raise ValueError('Metadata frame count disagrees with stored transitions')
        self.timestamps = np.asarray(self.data['timestamp'][:], dtype=float)
        self.final = EpisodeFields(self.root, final=True, schema=self.schema)
        validate_final_fields(self.data, self.final, self.schema)
        for name, value in self.final.arrays():
            if value.shape != self.data[name].shape[1:] or value.dtype != self.data[name].dtype:
                raise ValueError(f'{name}: final dtype/shape differs from transitions')
        self.durations, self.counts = action_timing(self.timestamps, self.final['timestamp'][()],
                                                  self.physics_hz, self.fps)
        durations = self.durations
        self.ticks = np.r_[0, np.cumsum(self.counts)]
        if 'physics_step_count' in self.data and not np.array_equal(self.data['physics_step_count'][:], self.counts):
            raise ValueError('Control counts disagree with observation timestamps')
        self.success, self.truncated = outcome_flags(self.metadata['end_reason'], replay=bool(self.metadata.get('replay')))
        if type(self.metadata.get('success')) is not bool or self.metadata['success'] != self.success:
            raise ValueError('Episode success disagrees with end_reason')
        sim_times = validate_simulation_times(self.data['sim_time'][:], self.final['sim_time'][()], durations)
        EpisodeEnding(self.metadata['post_success_seconds'])
        from .outcome import locate_success
        self.success_location = locate_success(self.metadata['success_sim_time'], sim_times,
                                               np.r_[self.timestamps, self.final['timestamp'][()]])
        if self.success and self.success_location is None:
            raise ValueError('Successful episode requires a first success simulation time')
        self.checkpoint = self.metadata.get('initial_sim_state')
        self.initialization = read_initialization(self.root)
        validate_prelude(self.initialization, physics_hz=self.physics_hz,
                         first_sim_time=sim_times[0], active_sides=self.active_sides)
        self._validate_named_observations()
        for name, shape in (('robot_joint_position', (2, 29)), ('robot_joint_velocity', (2, 29)),
                            ('object_pose', (None, 7)), ('object_velocity', (None, 6))):
            if name in self.data and (self.data[name].ndim != 3
                    or any(expected is not None and actual != expected
                           for actual, expected in zip(self.data[name].shape, (self.frames, *shape)))
                    or not np.isfinite(self.data[name][:]).all()):
                raise ValueError(f'Invalid {name}')
        object_counts = [self.data[name].shape[1] for name in ('object_pose', 'object_velocity') if name in self.data]
        if 'object_pose_paths' in self.metadata:
            object_counts.append(len(self.metadata['object_pose_paths']))
        if len(set(object_counts)) > 1:
            raise ValueError('Object observations and path ordering have inconsistent counts')
        quality = self.metadata.get('quality')
        try:
            matches = bool(quality['frames'] == self.frames
                           and np.isclose(quality['duration_s'], durations.sum(), atol=1e-6, rtol=0))
        except (KeyError, TypeError, ValueError):
            matches = False
        if not matches:
            self.diagnostic_warnings.append('Source quality summary missing or inconsistent; using stored transitions')
        self._validate_image_shapes()
        self._validate_depths()
        validate_videos(self.path.parent, self.metadata, self.data)
        self.mode = 'single_target'

    def prelude_requests(self):
        """Iterate the recorded preparation inputs in physics-step order."""
        return iter_prelude(self.initialization)

    def _validate_image_shapes(self):
        expected = (set() if self.metadata.get('rgb_capture') == 'deferred_to_replay' else set(self.metadata.get('camera_paths', {})))
        shapes = self.metadata.get('image_shapes', {})
        if set(shapes) != expected:
            raise ValueError('RGB cameras disagree with episode metadata')
        for name, shape in shapes.items():
            if (not isinstance(shape, list) or len(shape) != 3 or shape[-1] != 3
                    or any(type(size) is not int or size < 1 for size in shape)):
                raise ValueError(f'Invalid RGB shape: {name}')
            configuration = self.metadata.get('camera_configuration')
            if configuration is not None and shape[:2] != configuration['resolution'][::-1]:
                raise ValueError(f'RGB resolution disagrees with calibration: {name}')

    def _validate_depths(self):
        self.depths = self.root.get('data/depths', {})
        expected = ((set() if self.metadata.get('rgb_capture') == 'deferred_to_replay' else set(self.metadata.get('camera_paths', {})))
                    if self.metadata.get('save_depth') else set())
        if self.metadata.get('save_depth') and not expected:
            raise ValueError('Depth capture requires recorded cameras')
        if set(self.depths) != expected:
            raise ValueError('Depth cameras disagree with episode metadata')
        for name in expected:
            array = self.depths[name]
            if (array.ndim != 3 or array.shape[0] != self.frames or array.dtype != np.float32
                    or array.shape[1:] != tuple(self.metadata['image_shapes'][name][:2])
                    or array.chunks[0] != 1):
                raise ValueError(f'Invalid depth array: {name}')
            configuration = self.metadata.get('camera_configuration')
            if configuration is not None and array.shape[1:] != tuple(configuration['resolution'][::-1]):
                raise ValueError(f'Depth resolution disagrees with calibration: {name}')

    def depth(self, camera, row):
        """Read metric depth for a pre-action observation, 0 <= row < frames."""
        if not 0 <= row < self.frames:
            raise IndexError('Depth frame is outside the episode')
        return self.depths[camera][row]

    def wrist_pose(self, row=0):
        if not 0 <= row <= self.frames:
            raise IndexError('Wrist frame is outside the episode')
        return np.asarray(self.final['wrist_pose'][()] if row == self.frames else self.data['wrist_pose'][row])

    @property
    def done(self):
        result = np.zeros(self.frames, dtype=bool)
        result[-1] = True
        return result

    def ending_flags(self):
        """Derived transition flags; success time is independent of episode ending."""
        done = self.done
        return dict(done=done, terminated=done & ~np.bool_(self.truncated),
                    truncated=done & np.bool_(self.truncated))

    @property
    def observation_success(self):
        """Latched success at each pre-action observation; final state is separate."""
        result = np.zeros(self.frames, dtype=bool)
        if self.success_location is not None:
            result[self.success_location['observation_index']:] = True
        return result

    def camera_pose(self, row=0):
        """World camera poses from measured canonical wrists and recorded fixed mounts."""
        from dexjoco2.simulation.camera_calibration import CAMERA_NAMES, validate_configuration, camera_world_transforms
        from dexjoco2.robots.panda_sharpa import matrix_to_pose7
        if not 0 <= row <= self.frames:
            raise IndexError('Camera frame is outside the episode')
        cameras = validate_configuration(self.metadata['camera_configuration'])['cameras']
        world = camera_world_transforms(self.wrist_pose(row), self.metadata['robot_frames'], cameras)
        return matrix_to_pose7(np.stack([world[name] for name in CAMERA_NAMES]))

    def _validate_named_observations(self):
        for name, shape in (('wrist_pose', (2, 7)), ('robot_joint_position', (2, 29)),
                            ('robot_joint_velocity', (2, 29))):
            for fields, expected in ((self.data, (self.frames, *shape)), (self.final, shape)):
                if name not in fields or fields[name].shape != expected or not np.isfinite(fields[name][...]).all():
                    raise ValueError(f'Invalid named observation: {name}')
                if name == 'wrist_pose' and not np.allclose(
                        np.linalg.norm(fields[name][...][..., 3:7], axis=-1), 1., atol=1e-6, rtol=0):
                    raise ValueError('Invalid wrist_pose quaternion')
        initial = self.metadata.get('initial_object_poses')
        if not isinstance(initial, dict):
            raise ValueError('Missing initial_object_poses metadata')
        for name, value in initial.items():
            pose = np.asarray(value, dtype=float)
            if (not name.endswith('_pose') or pose.shape != (7,) or not np.isfinite(pose).all()
                    or not np.isclose(np.linalg.norm(pose[3:]), 1., atol=1e-6, rtol=0)):
                raise ValueError(f'Invalid initial task pose: {name}')

    def check_configuration(self, runtime, task):
        from .differences import report_replay_fields
        report_replay_fields(self.metadata, training_metadata(), ('request_controller',))
        actual = simulation_configuration(runtime)
        saved = self.metadata.get('simulation_configuration')
        self.configuration_differences = {
            key: dict(source=saved.get(key), replay=actual.get(key))
            for key in sorted(saved.keys() | actual.keys()) if saved.get(key) != actual.get(key)
        } if saved is not None else {}
        # Execute the saved action schedule on its recorded physics timestep.
        if 'physics_dt' in self.configuration_differences:
            raise ValueError('Source simulation configuration differs: physics_dt: '
                             f'{self.configuration_differences["physics_dt"]}')
        report_replay_fields(saved or {}, actual, tuple(self.configuration_differences),
                             prefix='simulation_configuration.')
        sensor = getattr(task, 'tactile', None)
        if sensor is not None and isinstance(self.metadata.get('tactile'), dict):
            report_replay_fields(self.metadata['tactile'], sensor.metadata,
                                 ('method', 'depth_parameters', 'finger_bounds', 'topology_warnings', 'topology_report',
                                  'query_geometry', 'max_depth_mm', 'update_period', 'update_mode', 'mesh_prim_paths'), prefix='tactile.')
        task.report_replay_metadata(self.metadata)
        return actual
