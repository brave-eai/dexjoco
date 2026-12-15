"""Pure Manus wire decoding; no SDK, transport, local clock or simulator."""
import numpy as np
from .proto import raw_clock_pb2

MAX_RAW_BYTES = 16384
UTC_ENCODING = 1  # Unix seconds + nanoseconds, millisecond source resolution.


def load_proto():
    from .proto import sharpa_hand_pb2
    return sharpa_hand_pb2


def raw_poses(message, side):
    return np.asarray([(p.position.x, p.position.y, p.position.z, p.orientation.w,
                        p.orientation.x, p.orientation.y, p.orientation.z)
                       for p in getattr(message, side + '_mocap_pose')], dtype=float).reshape(-1, 7)


def wire_clock(payload, stamp):
    """Require the UTC clock published by the corrected Manus client."""
    fields = raw_clock_pb2.RawClockFields.FromString(payload)
    if fields.stamp_encoding != UTC_ENCODING:
        raise ValueError('Missing or unsupported Manus UTC encoding; start scripts/teleop/start_manus.py')
    if (not fields.manus_timestamp or not 0 <= stamp[0] <= 2**31 - 1
            or not 0 <= stamp[1] < 1_000_000_000 or stamp[1] % 1_000_000):
        raise ValueError('Invalid UTC Manus timestamp')
    return fields.stamp_encoding, fields.manus_timestamp
