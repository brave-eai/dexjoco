"""Wire helpers shared with the worker. Only load_proto reads the local SDK."""
from functools import lru_cache
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
from .proto import raw_clock_pb2

MAX_RAW_BYTES = 16384
UTC_ENCODING = 1  # Unix seconds + nanoseconds, millisecond source resolution.


def load_proto(root=None):
    """Build messages in memory without importing the SDK's Python 3.10 bindings."""
    if root is None:
        from dexjoco2.paths import sdk_root
        root = sdk_root()
    return _messages(Path(root).expanduser().resolve())


@lru_cache(maxsize=1)
def _messages(root):
    from google.protobuf.descriptor_pb2 import FileDescriptorSet
    from google.protobuf.message_factory import GetMessages
    compiler = root / 'client/third_party/protobuf/src/protoc'
    schema = root / 'retargeting_alg_release_V5.0/include/proto_hand/sharpa_hand.proto'
    try:
        descriptor = subprocess.check_output([
            str(compiler), f'--proto_path={schema.parent}', '--descriptor_set_out=/dev/stdout', schema.name])
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ImportError(f'Cannot load the Sharpa v1.2.0 Haptics protocol from {root}. '
                          'Check DEXJOCO2_SDK_ROOT and the bundled protoc executable.') from exc
    messages = GetMessages(FileDescriptorSet.FromString(descriptor).file)
    return SimpleNamespace(**{name: messages[f'proto.{name}']
                             for name in ('MocapKeypoints', 'HandAction', 'HapticFeedback')})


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
