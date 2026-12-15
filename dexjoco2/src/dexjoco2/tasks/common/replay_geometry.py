"""Restore declared, recorded geometry inputs without copying episode outcomes.

Tasks declare metadata-to-attribute bindings and geometry constructors. The replay
entry points own invocation; validation, diagnostics and copying live here. No
USD/PhysX state or task state is discovered or restored implicitly.
"""
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, fields, is_dataclass, replace
from functools import wraps
import math

import numpy as np

from dexjoco2.data.differences import report_difference


def _plain(value):
    if is_dataclass(value):
        return {f.name: _plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    return value


def _finite_numbers(value):
    """Reject strings/bools as well as nonfinite or ragged numeric inputs."""
    if isinstance(value, Mapping):
        for child in value.values():
            _finite_numbers(child)
        return
    if isinstance(value, (list, tuple)):
        for child in value:
            _finite_numbers(child)
        return
    if type(value) in (float, int):
        if not math.isfinite(value):
            raise ValueError('Geometry must contain finite numeric values')
        return
    array = np.asarray(value)
    if array.dtype.kind not in 'fiu' or not np.isfinite(array).all():
        raise ValueError('Geometry must contain finite numeric values')


def geometry_record(cls):
    """Decode a complete geometry dataclass using its existing semantic checks."""
    names = {f.name for f in fields(cls)}

    def decode(value):
        if not isinstance(value, Mapping) or set(value) != names:
            raise ValueError(f'Expected complete {cls.__name__} fields: {sorted(names)}')
        _finite_numbers(value)
        return cls(**value)

    return decode


def geometry_array(shape, *, positive=False, nonnegative=False, unit=False, integer=False):
    def decode(value):
        _finite_numbers(value)
        result = np.asarray(value, dtype=float)
        if (result.ndim != len(shape) or any(n != actual if n is not None else actual < 1
                                            for n, actual in zip(shape, result.shape))
                or (positive and np.any(result <= 0))
                or (nonnegative and np.any(result < 0))
                or (unit and not np.allclose(np.linalg.norm(result, axis=-1), 1, atol=1e-6, rtol=0))
                or (integer and (np.any(result != np.floor(result))
                                 or np.any(result >= 2.**63) or np.any(result < -2.**63)))):
            raise ValueError(f'Invalid geometry array: expected {shape}')
        return result.astype(np.int64) if integer else result.copy()

    return decode


def geometry_scalar(*, positive=False, nonnegative=False):
    decode = geometry_array((), positive=positive, nonnegative=nonnegative)
    return lambda value: float(decode(value))


def geometry_mapping(decode):
    def checked(value):
        if not isinstance(value, Mapping) or not value or any(not isinstance(k, str) for k in value):
            raise ValueError('Expected a nonempty geometry mapping')
        return {k: decode(v) for k, v in value.items()}
    return checked


def geometry_sequence(decode, *, length=None):
    def checked(value):
        if (not isinstance(value, (list, tuple)) or not value
                or (length is not None and len(value) != length)):
            raise ValueError('Invalid geometry sequence length')
        return [decode(v) for v in value]
    return checked


def geometry_matrix(value):
    """Row-vector USD transform; preserves recorded bits after validation."""
    from dexjoco2.simulation.camera_calibration import checked_matrix
    return checked_matrix(geometry_array((4, 4))(value).T, 'task geometry').T.copy()


def validate_bounds(values, lower, upper):
    if np.any(np.asarray(values[lower]) >= np.asarray(values[upper])):
        raise ValueError(f'Geometry bounds must increase: {lower}, {upper}')


@dataclass(frozen=True)
class GeometryField:
    source: str
    target: str
    decode: Callable
    # Multiple existing metadata fields may describe the same physical input.
    mirrors: tuple[str, ...] = ()
    encode: Callable = _plain
    describe_difference: Callable | None = None


def _recorded(metadata, path):
    value = metadata
    for part in path.split('.'):
        if not isinstance(value, Mapping) or part not in value:
            raise ValueError(f'Missing recorded replay geometry: {path}')
        value = value[part]
    return value


def _same_geometry(a, b):
    if isinstance(a, str) or isinstance(b, str):
        return isinstance(a, str) and isinstance(b, str) and a == b
    if isinstance(a, Mapping) or isinstance(b, Mapping):
        return (isinstance(a, Mapping) and isinstance(b, Mapping) and a.keys() == b.keys()
                and all(_same_geometry(a[k], b[k]) for k in a))
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        if not isinstance(a, (list, tuple)) or not isinstance(b, (list, tuple)) or len(a) != len(b):
            return False
        try:
            aa, bb = np.asarray(a), np.asarray(b)
        except ValueError:  # Mesh sequences can contain differently sized arrays.
            return all(_same_geometry(x, y) for x, y in zip(a, b))
        if aa.dtype.kind in 'fiu' and bb.dtype.kind in 'fiu':
            return aa.shape == bb.shape and np.allclose(aa, bb, rtol=0, atol=1e-12)
        return all(_same_geometry(x, y) for x, y in zip(a, b))
    a, b = np.asarray(a), np.asarray(b)
    # Suppress only metadata roundoff. Inputs are restored exactly; replay
    # observation tolerances and calculated contact times are never changed.
    return a.shape == b.shape and np.allclose(a, b, rtol=0, atol=1e-12)


def _target(task, path):
    for name in path.split('.'):
        task = getattr(task, name)
    return task


def _assignments(task, values):
    tree = {}
    for path, value in values.items():
        node = tree
        parts = path.split('.')
        for name in parts[:-1]:
            node = node.setdefault(name, {})
        node[parts[-1]] = (deepcopy(value),)

    def prepare(owner, branch):
        changes, operations = {}, []
        for name, subtree in branch.items():
            current = getattr(owner, name)
            if isinstance(subtree, tuple):
                value = subtree[0]
            else:
                value, nested = prepare(current, subtree)
                operations.extend(nested)
            if value is not current:
                changes[name] = value
        if is_dataclass(owner) and owner.__dataclass_params__.frozen:
            # Coupled dimensions must pass dataclass validation together.
            return replace(owner, **changes), operations
        operations.extend((owner, name, value) for name, value in changes.items())
        return owner, operations

    return prepare(task, tree)[1]


def _validate(task, values):
    validator = getattr(task, 'replay_geometry_validator', None)
    if validator is not None:
        validator(values)


def with_replay_geometry(method):
    """Capture declared inputs from live values in the task's metadata method."""
    @wraps(method)
    def wrapped(task):
        metadata = deepcopy(method(task))
        decoded = {}
        for field in task.replay_geometry_fields:
            value = field.encode(_target(task, field.target))
            try:
                decoded[field.target] = field.decode(deepcopy(value))
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f'Invalid collected geometry {field.source}: {exc}') from exc
            for path in (field.source, *field.mirrors):
                node = metadata
                parts = path.split('.')
                for name in parts[:-1]:
                    node = node.setdefault(name, {})
                if parts[-1] in node and _plain(node[parts[-1]]) != _plain(value):
                    raise ValueError(f'Collection geometry contradicts declared input: {path}')
                node[parts[-1]] = deepcopy(value)
        _validate(task, decoded)
        return metadata
    return wrapped


def reapply_replay_geometry(task):
    """Restore accepted inputs after reset-owned caches are rebuilt, before use."""
    for owner, name, value in _assignments(task, vars(task).get('_replay_geometry_values', {})):
        setattr(owner, name, value)


def decode_replay_geometry(task, metadata):
    """Validate a record using either the task class or a live task, without Kit."""
    values = {}
    for field in getattr(task, 'replay_geometry_fields', ()):
        saved = _recorded(metadata, field.source)
        try:
            restored = field.decode(deepcopy(saved))
            for mirror in field.mirrors:
                other = _recorded(metadata, mirror)
                _finite_numbers(other)
                if _plain(saved) != _plain(other):
                    raise ValueError(f'Inconsistent geometry: {field.source} and {mirror}')
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f'Invalid recorded replay geometry {field.source}: {exc}') from exc
        values[field.target] = restored
    _validate(task, values)
    return values


def restore_replay_geometry(task, metadata):
    """Validate every declared input before changing any task attribute.

    Reset-owned caches must call reapply_replay_geometry before measurements.
    Reconstructing geometry objects also discards their stale derived caches.
    Missing bindings mean the task has not declared geometry restoration, not
    that its derived geometry has been checked for exact reproducibility.
    """
    values = decode_replay_geometry(task, metadata)
    pending = []
    for field in getattr(task, 'replay_geometry_fields', ()):
        restored = values[field.target]
        current = field.encode(_target(task, field.target))
        encoded = field.encode(restored)
        if isinstance(encoded, Mapping) and isinstance(current, Mapping) and encoded.keys() != current.keys():
            raise ValueError(f'Recorded geometry structure differs: {field.source}')
        changed = not _same_geometry(encoded, current)
        if changed:
            if field.describe_difference is not None:
                encoded, current = field.describe_difference(encoded), field.describe_difference(current)
            pending.append((field.source, encoded, current))
    operations = _assignments(task, values)
    for source, recorded, current in pending:
        report_difference(source, recorded, current)
    task._replay_geometry_values = deepcopy(values)
    for owner, name, value in operations:
        setattr(owner, name, value)
