"""Lossless per-physics-step inputs used to reconstruct observation zero."""
import numpy as np

from dexjoco2.control.actions import REQUEST_FIELDS, SIDES, validate_action


def pack_prelude(requests):
    """Pack captured requests without quantizing their floating-point values."""
    names = set(requests[0]) if requests else set()
    if (not requests or set(REQUEST_FIELDS) != names
            or any(set(request) != names for request in requests)):
        raise ValueError('Incomplete prelude requests')
    arrays = {name: np.stack([request[name] for request in requests]) for name in names}
    validate_prelude(arrays)
    return arrays


def iter_prelude(arrays):
    for row in range(len(arrays['request_action'])):
        yield {name: arrays[name][row] for name in REQUEST_FIELDS}


def validate_prelude(arrays, *, physics_hz=None, first_sim_time=None, active_sides=SIDES):
    if set(REQUEST_FIELDS) != set(arrays):
        raise ValueError('Incomplete initialization/prelude fields')
    count = len(arrays['request_action']) if arrays['request_action'].ndim else 0
    for name, shape in REQUEST_FIELDS.items():
        value = arrays[name]
        dtype = np.dtype('bool' if name == 'request_arm_update' else 'float64')
        if count < 1 or value.shape != (count, *shape) or value.dtype != dtype or not np.isfinite(value).all():
            raise ValueError(f'Invalid prelude {name}: expected nonempty finite {dtype} array (P,{shape})')
    for action in arrays['request_action']:
        validate_action(action)
    blend = arrays['request_hand_blend']
    if np.any(blend < 0) or np.any(blend > 1):
        raise ValueError('Invalid prelude schedule: hand blend outside [0,1]')
    if any(arrays['request_arm_update'][:, SIDES.index(side)].any() for side in SIDES if side not in active_sides):
        raise ValueError('Prelude must not update inactive arms')
    if physics_hz is not None:
        times = np.r_[arrays['request_sim_time'], first_sim_time]
        if not np.allclose(np.diff(times), 1 / physics_hz, atol=1e-7, rtol=0):
            raise ValueError('Invalid prelude schedule')


def read_initialization(root):
    group = root.get('initialization')
    if group is None or not hasattr(group, 'array_keys') or set(REQUEST_FIELDS) != set(group):
        raise ValueError('Incomplete initialization/prelude history')
    arrays = {}
    for name in group:
        value = group[name]
        if not hasattr(value, 'dtype'):
            raise ValueError(f'Invalid prelude array: {name}')
        arrays[name] = value[...]
    validate_prelude(arrays)
    return arrays


def write_initialization(root, arrays, compressor):
    validate_prelude(arrays)
    group = root.create_group('initialization')
    for name, value in arrays.items():
        group.create_dataset(name, data=value, chunks=(64, *value.shape[1:]), compressor=compressor)
