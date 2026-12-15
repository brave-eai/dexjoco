"""Episode field declarations, metadata and shared validation, without Isaac."""
from dataclasses import dataclass, replace
from collections.abc import Mapping
import numpy as np

from dexjoco2.control.actions import SIDES, active_sides_for_mode, validate_action
from dexjoco2.robots.panda_sharpa import ARM_JOINTS, HAND_SLOTS, WRIST_DEFINITION, hand_joint_names


def training_metadata():
    return dict(hands=list(SIDES), fingers=['thumb', 'index', 'middle', 'ring', 'pinky'],
                quaternion_order='wxyz', wrist_frame='canonical Sharpa wrist, world coordinates',
                action_pose_frame='canonical Sharpa wrist, world coordinates',
                wrist_definition=WRIST_DEFINITION,
                hand_joint_names={side: list(hand_joint_names(side)) for side in SIDES},
                robot_joint_names={side: list(ARM_JOINTS + hand_joint_names(side)) for side in SIDES},
                joint_position_units='rad', joint_velocity_units='rad/s',
                action_layout=dict(shape=[58], sides=list(SIDES), per_side=29,
                    position=dict(slice=[0, 3], units='m', frame='world'),
                    orientation=dict(slice=[3, 7], order='wxyz', frame='world'),
                    hand=dict(slice=[7, 29], units='rad', order='hand_joint_names')),
                hand_slot_ids=sorted(HAND_SLOTS.values()),
                request_controller=dict(ik='Lula canonical_wrist', position_tolerance=.001,
                    input_frame='canonical Sharpa wrist, world coordinates',
                    orientation_tolerance=.01, warm_start='measured arm joints',
                    failure='hold previous accepted arm target', hand='IsaacHandController',
                    scheduling='one IK attempt at first physics step of each action; hold joint targets until next action',
                    hand_blend=1.0))


@dataclass(frozen=True)
class Field:
    group: str
    dtype: str
    shape: tuple = ()
    final: bool = False
    required: bool = False
    units: str | None = None


def task_field(dtype='float64', shape=(), *, units=None):
    return Field('task', dtype, shape, final=True, required=True, units=units)


def validate_semantic_metadata(metadata):
    """Execution mode is explicit; declared units/layout must not contradict the data."""
    if 'operation_mode' not in metadata:
        raise ValueError('Missing operation_mode; active sides must be explicit')
    active = active_sides_for_mode(metadata['operation_mode'])
    expected = training_metadata()
    for name in ('joint_position_units', 'joint_velocity_units', 'quaternion_order',
                 'action_pose_frame', 'wrist_frame', 'action_layout'):
        if name in metadata and metadata[name] != expected[name]:
            raise ValueError(f'Invalid data convention: {name}')
    return active


TACTILE_FIELDS = ('tactile', 'finger_wrench', 'contact_report_fresh',
                  'tactile_sim_time', 'contact_sim_time')
COMMON_FIELDS = {
    'action': Field('', 'float64', (58,), final=False, required=True),
    'timestamp': Field('', 'float64', final=True, required=True, units='s'),
    'wrist_pose': Field('observation', 'float32', (2, 7), final=True, required=True, units='xyz:m; quaternion:unitless'),
    'robot_joint_position': Field('observation', 'float32', (2, 29), final=True, required=True, units='rad'),
    'robot_joint_velocity': Field('observation', 'float32', (2, 29), final=True, required=True, units='rad/s'),
    'object_pose': Field('observation', 'float32', (None, 7), final=True, units='xyz:m; quaternion:unitless'),
    'object_velocity': Field('observation', 'float32', (None, 6), final=True, units='linear:m/s; angular:rad/s'),
    'tactile': Field('observation', 'float32', (2, 5, None, None), units='mm'),
    'finger_wrench': Field('observation', 'float32', (2, 5, 6)),
    'contact_report_fresh': Field('observation', 'bool', (2, 5)),
    'sim_time': Field('observation', 'float64', final=True, required=True, units='s'),
    **{name: Field('observation', 'float64', units='s') for name in
       ('contact_sim_time', 'tactile_sim_time')},
    'arm_following_after_action': Field('diagnostics/controller', 'bool', (2,), final=False),
    'physics_joint_command': Field('diagnostics/controller', 'float64', (None, 2, 29), final=False),
    'physics_step_count': Field('diagnostics/controller', 'int64', final=False),
    'haptic_force_candidate': Field('diagnostics/controller', 'float32', (2, 5), units='N'),
    'haptic_force_published': Field('diagnostics/device', 'float32', (2, 5), units='N'),
    **{name: Field('diagnostics/device', 'float64', units='s') for name in
       ('observation_pack_time', 'haptic_publish_time')},
    **{name: Field('diagnostics/device', 'int64') for name in ('haptic_frame_id', 'haptic_subscribers')},
    **{name: Field('diagnostics/device', 'float64', (2,), units='s') for name in
       ('hand_action_receive_time', 'hand_action_header_stamp', 'hand_source_age')},
    'glove_node_pose': Field('teleop', 'float64', (2, 25, 7), units='xyz:m; quaternion:unitless'),
    'glove_node_pose_valid': Field('teleop', 'bool', (2,)),
    'hand_source_stamp': Field('teleop', 'int64', (2, 2), units='Unix seconds, nanoseconds'),
    'vive_receive_time': Field('teleop', 'float64', units='s; host monotonic'),
    'vive_pose': Field('teleop', 'float64', (2, 4, 4), units='translation:m; rotation:unitless'),
    'teleop_prefilter_action': Field('teleop', 'float64', (58,)),
    **{name: Field('diagnostics/device', 'int64', (2,)) for name in
       ('hand_source_seq', 'hand_source_ingress_ns', 'hand_source_completed_ns',
        'hand_source_published_ns', 'hand_source_raw_size')},
    **{name: Field('diagnostics/device', 'uint8', (2, 16)) for name in
       ('hand_source_session', 'hand_source_clock')},
    'hand_source_raw_bytes': Field('diagnostics/device', 'uint8', (2, 16384)),
    'source_frame_index': Field('diagnostics/replay', 'int64', final=True),
    'replay_timing_seconds': Field('diagnostics/replay', 'float64', (5,), final=False),
    'replay_render_update_seconds': Field('diagnostics/replay', 'float64', (None,), final=False),
    'replay_capture_retry_renders': Field('diagnostics/replay', 'int64', final=False),
}


def episode_schema(metadata, *, task_fields, comparison_fields):
    """Build the stored-field contract from explicit task declarations and metadata."""
    overlap = task_fields.keys() & COMMON_FIELDS.keys()
    if overlap:
        raise ValueError(f'Task redeclares common fields: {sorted(overlap)}')
    fields = dict(COMMON_FIELDS, **task_fields)
    if 'tactile' in metadata:
        sensor = metadata['tactile']
        if sensor is None:
            fields = {name: spec for name, spec in fields.items() if name not in TACTILE_FIELDS}
        elif isinstance(sensor, Mapping):
            for name in TACTILE_FIELDS:
                fields[name] = replace(fields[name], required=True)
        else:
            raise ValueError('Tactile metadata must be a mapping or None')
    debug_fields = ('physics_joint_command', 'physics_step_count', 'haptic_force_candidate',
                    'haptic_frame_id', 'haptic_subscribers', 'replay_timing_seconds',
                    'replay_render_update_seconds', 'replay_capture_retry_renders', 'source_frame_index')
    if not metadata.get('debug_enabled'):
        fields = {name: spec for name, spec in fields.items() if name not in debug_fields}
    if metadata.get('tactile', True) is None:
        fields.pop('haptic_force_candidate', None)
    teleop = metadata.get('teleop')
    recorded_teleop = teleop is not None and not metadata.get('replay')
    if recorded_teleop:
        glove = teleop.get('glove') if isinstance(teleop, Mapping) else None
        if not isinstance(glove, Mapping) or glove.get('timestamp_encoding') != 'unix_seconds_nanoseconds':
            raise ValueError('Missing or unsupported hand source timestamp encoding')
        input_filter = metadata.get('teleop_input_filter')
        mode = input_filter.get('mode') if isinstance(input_filter, Mapping) else None
        if mode not in ('none', 'one-euro'):
            raise ValueError('Missing or unsupported teleop input filter mode')
    for name in list(fields):
        spec = fields[name]
        research = spec.group == 'teleop'
        source_debug = (name.startswith('hand_source_') and not research) or name.startswith('hand_action_')
        if research:
            if not recorded_teleop or (name == 'teleop_prefilter_action' and mode == 'none'):
                del fields[name]
            else:
                fields[name] = replace(spec, required=True)
        elif source_debug:
            if not recorded_teleop or not metadata.get('debug_enabled'):
                del fields[name]
            else:
                fields[name] = replace(spec, required=True)
        elif name == 'observation_pack_time' and not metadata.get('debug_enabled'):
            del fields[name]
    comparisons = {'wrist_position': (2,), 'wrist_orientation': (2,),
                   'robot_joint_position': (2,), 'robot_joint_velocity': (2,),
                   'object_position': (None,), 'object_orientation': (None,), 'object_velocity': (None,),
                   'object_linear_velocity': (None,), 'object_angular_velocity': (None,)}
    for name in dict.fromkeys([*metadata.get('replay_comparison_fields', []), *comparison_fields]):
        if name not in fields or not fields[name].final or name in comparisons:
            raise ValueError(f'Invalid replay comparison field: {name}')
        comparisons[name] = fields[name].shape
    if metadata.get('replay') and metadata.get('debug_enabled'):
        for name, shape in comparisons.items():
            key = name + '_source_error'
            if key in fields:
                raise ValueError(f'Duplicate replay error field: {key}')
            fields[key] = Field('diagnostics/replay', 'float64', shape, final=True)
    return fields


def validate_fields(fields, schema, *, final=False, batched=False):
    required = {name for name, spec in schema.items() if spec.required and (not final or spec.final)}
    missing = required - fields.keys()
    if missing:
        raise ValueError(f'Missing required fields: {sorted(missing)}')
    for name, value in fields.items():
        if name not in schema:
            raise ValueError(f'Undeclared episode field: {name}')
        spec = schema[name]
        if final and not spec.final:
            raise ValueError(f'{name}: not allowed in final observation')
        array = value if hasattr(value, 'dtype') else np.asarray(value)
        shape = array.shape[1:] if batched else array.shape
        if array.dtype.name != spec.dtype or len(shape) != len(spec.shape) or any(
                expected is not None and actual != expected for actual, expected in zip(shape, spec.shape)):
            raise ValueError(f'{name}: expected dtype {spec.dtype}, shape {spec.shape}; got {array.dtype}, {shape}')
        # Stored sensor histories are checked one chunk at a time on read.
        if not batched and name in ('tactile', 'finger_wrench') and not np.isfinite(array).all():
            raise ValueError(f'{name}: nonfinite sensor values')
        # Validate low-dimensional state without materializing whole sensor histories.
        if spec.group == 'task' or name in ('wrist_pose', 'robot_joint_position', 'robot_joint_velocity',
                                           'object_pose', 'object_velocity', 'sim_time'):
            values = np.asarray(array[...])
            if not np.isfinite(values).all():
                raise ValueError(f'Invalid named observation: {name}: nonfinite values')
            if name in ('wrist_pose', 'object_pose') and not np.allclose(
                    np.linalg.norm(values[..., 3:7], axis=-1), 1., atol=1e-6, rtol=0):
                raise ValueError(f'Invalid {name} quaternion')
        if name == 'action':
            values = np.asarray(array[...])
            for action in values if batched else (values,):
                validate_action(action)


def validate_final_fields(data, final, schema):
    expected = {name for name in data if schema[name].final}
    if set(final) != expected:
        raise ValueError(f'Final observation fields differ: missing={sorted(expected-set(final))}, '
                         f'extra={sorted(set(final)-expected)}')


def action_timing(timestamps, final_timestamp, physics_hz, fps):
    from dexjoco2.control.actions import step_ratio
    cycle = step_ratio(physics_hz, fps)
    timestamps = np.asarray(timestamps, dtype=float)
    if timestamps.ndim != 1 or not timestamps.size or not np.isfinite(timestamps).all():
        raise ValueError('Invalid observation timestamps')
    boundaries = np.r_[timestamps, final_timestamp]
    if not np.isfinite(boundaries).all() or abs(boundaries[0]) > 1e-9:
        raise ValueError('Invalid initial/final timestamp')
    durations = np.diff(boundaries)
    counts = np.rint(durations * physics_hz).astype(np.int64)
    if (np.any(counts < 1) or np.any(counts > cycle) or np.any(counts[:-1] != cycle)
            or not np.allclose(durations, counts / physics_hz, atol=1e-9, rtol=0)):
        raise ValueError('Invalid action intervals: only the final cycle may be short')
    return durations, counts
