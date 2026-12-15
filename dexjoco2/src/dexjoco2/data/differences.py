"""Report differences between a recording and the current simulation.

These comparisons are diagnostics, not format migrations or execution gates.
Source metadata is never changed to match the current task.
"""
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
import json
import warnings


_collector = ContextVar('replay_differences', default=None)
_missing = object()


@contextmanager
def collect_replay_differences():
    records = []
    token = _collector.set(records)
    try:
        yield records
    finally:
        _collector.reset(token)


def report_difference(field, source, replay, *, source_present=True, replay_present=True):
    source_present = source_present and source is not _missing
    replay_present = replay_present and replay is not _missing
    record = dict(field=field,
                  source=source if source_present else None,
                  replay=replay if replay_present else None,
                  source_present=source_present,
                  replay_present=replay_present)
    record['message'] = f'Replay differs: {field}: source={record["source"]!r}, replay={record["replay"]!r}'
    records = _collector.get()
    if records is None:
        warnings.warn(record['message'], UserWarning, stacklevel=2)
    elif record not in records:
        records.append(record)
        print('REPLAY_WARNING ' + json.dumps(record), flush=True)


def _value(document, field):
    for key in field.split('.'):
        if not isinstance(document, Mapping) or key not in document:
            return _missing
        document = document[key]
    return document


def report_replay_fields(saved: Mapping, current: Mapping, fields: tuple[str, ...],
                         *, prefix: str = '') -> None:
    """Compare explicit fields, including missing snapshots, without blocking actions."""
    for field in fields:
        before, after = _value(saved, field), _value(current, field)
        if before != after:
            report_difference(prefix + field, before, after)


def report_robot_frame_differences(saved, current):
    """Report model/calibration drift; valid requests still execute in world wrist space."""
    import numpy as np
    from dexjoco2.robots.panda_sharpa import SIDES, validate_robot_frames
    validate_robot_frames(saved)
    validate_robot_frames(current)
    for side in SIDES:
        before, after = saved['sides'][side], current['sides'][side]
        prefix = f'robot_frames.sides.{side}.'
        for name in ('world_from_base', 'link7_to_canonical_wrist'):
            # Live PhysX mount calibration contains floating-point roundoff.
            if not np.allclose(before[name], after[name], atol=1e-6, rtol=0):
                report_difference(prefix + name, before[name], after[name])
        report_replay_fields(before, after, ('robot_path', 'base_frame', 'ik_frame',
            'flange_frame', 'wrist_origin_frame', 'calibration_source', 'kinematics_files'), prefix=prefix)
