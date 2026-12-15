"""Receive Manus/Sharpa messages without importing MuJoCo or the vendor SDK.

The protocol and joint names match dexjoco2.teleop.manus. Python bindings are
bundled in dexjoco2.protocols.proto, with a wire-compatible exact-source extension.
Both ZMQ sockets belong to the receiving thread; the sim reads snapshots.
"""
from dataclasses import dataclass
import threading
import time
from types import MappingProxyType

import numpy as np
from google.protobuf.message import DecodeError

from dexjoco2.control.actions import SIDES
from dexjoco2.control.hand import validate_angles
from dexjoco2.protocols.proto import action_source_pb2
from dexjoco2.protocols.manus import MAX_RAW_BYTES, load_proto, raw_poses, wire_clock
from .retarget import clock_id

DEFAULT_HAND_ADDRESS = 'tcp://localhost:6668'
DEFAULT_MOCAP_ADDRESS = 'tcp://localhost:2044'


def _stamp(header):
    if not 0 <= header.stamp.nanosec < 1_000_000_000:
        raise ValueError('Invalid header nanoseconds')
    return float(header.stamp.sec) + header.stamp.nanosec * 1e-9


@dataclass(frozen=True)
class HandActionFrame:
    angles: object
    receive_time: float
    header_stamp: float
    frame_id: str
    error: str = ''
    source: object = None


@dataclass(frozen=True)
class HandSource:
    session_id: bytes
    clock_id: bytes
    source_seq: int
    result_seq: int
    ingress_ns: int
    completed_ns: int
    published_ns: int
    stamp: tuple
    raw_payload: bytes
    poses: object
    filter_alpha: float
    stamp_encoding: int
    manus_timestamp: int

    @property
    def input_time(self):
        return self.ingress_ns * 1e-9


def _parse_source(origin, side, pb, receive_time):
    if origin.version != 1:
        raise ValueError('Unsupported action provenance version')
    if len(origin.session_id) != 16 or origin.clock_id != clock_id():
        raise ValueError('Action provenance requires the same host monotonic clock')
    if not np.isfinite(origin.filter_alpha) or not 0 < origin.filter_alpha <= 1:
        raise ValueError('Invalid retarget filter coefficient')
    if not origin.HasField(side):
        raise ValueError('Missing hand source')
    source = getattr(origin, side)
    if source.source_seq < 1 or source.result_seq < 1:
        raise ValueError('Invalid hand source sequence')
    if not 0 < source.ingress_ns <= source.completed_ns <= origin.published_ns <= int(receive_time * 1e9) + 1000:
        raise ValueError('Invalid hand source clocks')
    if not 0 < len(source.raw_mocap) <= MAX_RAW_BYTES:
        raise ValueError('Invalid archived raw packet size')
    raw = pb.MocapKeypoints.FromString(source.raw_mocap)
    _stamp(raw.header)
    encoding, original_timestamp = wire_clock(source.raw_mocap, (raw.header.stamp.sec, raw.header.stamp.nanosec))
    poses = raw_poses(raw, side)
    if poses.shape != (25, 7) or not np.isfinite(poses).all() or not np.any(poses):
        raise ValueError('Invalid source keypoints')
    poses.setflags(write=False)
    return HandSource(origin.session_id, origin.clock_id, source.source_seq, source.result_seq,
                      source.ingress_ns, source.completed_ns, origin.published_ns,
                      (raw.header.stamp.sec, raw.header.stamp.nanosec), source.raw_mocap,
                      poses, origin.filter_alpha, encoding, original_timestamp)


@dataclass(frozen=True)
class MocapFrame:
    poses: object
    receive_time: float
    header_stamp: float
    frame_id: str


def parse_hand_action(payload, pb, receive_time):
    message = pb.HandAction.FromString(payload)
    stamp = _stamp(message.header)
    extension = action_source_pb2.ActionSourceFields.FromString(payload)
    frames = {}
    for side in SIDES:
        joint = getattr(message, f'joint_{side}')
        error = ''
        source = None
        angles = dict(zip(joint.name, joint.position))
        try:
            if len(joint.name) != len(joint.position):
                raise ValueError('Joint name/position counts differ')
            if len(joint.name) != len(angles):
                raise ValueError('Duplicate joint names')
            validate_angles(angles, side)
            if extension.HasField('provenance'):
                source = _parse_source(extension.provenance, side, pb, receive_time)
        except (ValueError, DecodeError) as exc:
            error = str(exc)
        frames[side] = HandActionFrame(MappingProxyType(angles), receive_time, stamp, message.header.frame_id, error, source)
    return MappingProxyType(frames)


def parse_mocap(payload, pb, receive_time):
    message = pb.MocapKeypoints.FromString(payload)
    poses = {}
    for side in SIDES:
        values = [
            (pose.position.x, pose.position.y, pose.position.z, pose.orientation.w,
             pose.orientation.x, pose.orientation.y, pose.orientation.z)
            for pose in getattr(message, f'{side}_mocap_pose')
        ]
        array = np.asarray(values, dtype=float).reshape(-1, 7)
        # Check per-side validity in status(); an unused glove must not poison
        # the valid hand in the same protobuf envelope.
        array.setflags(write=False)
        poses[side] = array
    return MocapFrame(MappingProxyType(poses), receive_time, _stamp(message.header), message.header.frame_id)


@dataclass(frozen=True)
class ManusSnapshot:
    hands: object = None
    mocap: MocapFrame | None = None
    action_error: str = ''
    mocap_error: str = ''
    worker_error: str = ''

    def status(self, side, now, timeout=0.25, require_mocap=True):
        if side not in SIDES:
            raise ValueError(f'Unknown hand side: {side}')
        if self.worker_error:
            return f'Receiver error: {self.worker_error}'
        if self.action_error:
            return f'Invalid HandAction: {self.action_error}'
        if self.hands is None or side not in self.hands:
            return 'Waiting for HandAction'
        frame = self.hands[side]
        if frame.error:
            return 'Invalid hand data'
        if now - frame.receive_time > timeout:
            return 'HandAction timeout'
        if frame.source is not None:
            return 'Raw source timeout' if now - frame.source.input_time > timeout else 'Ready'
        if require_mocap:
            if self.mocap_error:
                return 'Invalid raw mocap'
            if self.mocap is None:
                return 'Waiting for raw mocap'
            if now - self.mocap.receive_time > timeout:
                return 'Raw mocap timeout'
            if side not in self.mocap.poses or not len(self.mocap.poses[side]):
                return 'Missing raw hand'
            if not np.isfinite(self.mocap.poses[side]).all():
                return 'Invalid raw hand'
        return 'Ready'


class SourceOrder:
    """Reject delayed results and messages from a retired retarget process."""
    def __init__(self):
        self.session = None
        self.retired = set()
        self.previous = {}

    def accept(self, hands):
        valid = {side: frame for side, frame in hands.items() if frame.source is not None}
        if not valid:
            return
        session = next(iter(valid.values())).source.session_id
        if session in self.retired:
            raise ValueError('Retired retarget session')
        previous = self.previous if session == self.session else {}
        for side, frame in valid.items():
            old_frame = previous.get(side)
            if old_frame is None:
                continue
            old, new = old_frame.source, frame.source
            if (new.result_seq < old.result_seq or new.source_seq < old.source_seq
                    or new.published_ns < old.published_ns or new.ingress_ns < old.ingress_ns):
                raise ValueError('Out-of-order hand source')
            if new.result_seq == old.result_seq and (
                    (new.source_seq, new.ingress_ns, new.completed_ns, new.raw_payload, new.filter_alpha)
                    != (old.source_seq, old.ingress_ns, old.completed_ns, old.raw_payload, old.filter_alpha)
                    or frame.angles != old_frame.angles):
                raise ValueError('Reused result changed its source or angles')
        if self.session is not None and self.session != session:
            self.retired.add(self.session)
        self.session = session
        self.previous = dict(previous, **valid)


class ManusSubscriber:
    """Background receiver; one merged HandAction preserves left/right timing."""
    def __init__(self, hand_address=DEFAULT_HAND_ADDRESS, mocap_address=DEFAULT_MOCAP_ADDRESS):
        import zmq
        self.pb = load_proto()
        self._zmq = zmq
        self._addresses = (hand_address, mocap_address)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._started = threading.Event()
        self._snapshot = ManusSnapshot()
        self._thread = threading.Thread(target=self._receive, name='manus-input', daemon=True)
        self._thread.start()
        if not self._started.wait(2.0):
            self.close()
            raise RuntimeError('Manus receiver did not start')
        if self.snapshot().worker_error:
            error = self.snapshot().worker_error
            self.close()
            raise RuntimeError(error)

    def _receive(self):
        zmq = self._zmq
        context = zmq.Context()
        sockets = []
        state = dict(hands=None, mocap=None, action_error='', mocap_error='', worker_error='')
        ordering = SourceOrder()
        try:
            poller = zmq.Poller()
            for address in self._addresses:
                sock = context.socket(zmq.SUB)
                sockets.append(sock)
                sock.setsockopt(zmq.CONFLATE, 1)
                sock.setsockopt(zmq.LINGER, 0)
                sock.setsockopt(zmq.SUBSCRIBE, b'')
                sock.connect(address)
                poller.register(sock, zmq.POLLIN)
            self._started.set()
            while not self._stop.is_set():
                ready = dict(poller.poll(10))
                for index, sock in enumerate(sockets):
                    if sock not in ready:
                        continue
                    payload = sock.recv()
                    received = time.monotonic()
                    field, error_field = ('hands', 'action_error') if index == 0 else ('mocap', 'mocap_error')
                    try:
                        parser = parse_hand_action if index == 0 else parse_mocap
                        parsed = parser(payload, self.pb, received)
                        if index == 0:
                            ordering.accept(parsed)
                        state[field] = parsed
                        state[error_field] = ''
                    except (ValueError, DecodeError) as exc:
                        # Malformed wire data is visible to the consumer; it does
                        # not refresh the receive time of the last valid frame.
                        state[error_field] = str(exc) or type(exc).__name__
                with self._lock:
                    self._snapshot = ManusSnapshot(**state)
        except Exception as exc:
            state['worker_error'] = str(exc) or type(exc).__name__
            with self._lock:
                self._snapshot = ManusSnapshot(**state)
        finally:
            self._started.set()
            for sock in sockets:
                sock.close()
            context.term()

    def snapshot(self):
        with self._lock:
            return self._snapshot

    def close(self):
        self._stop.set()
        self._thread.join(timeout=2.0)
        if self._thread.is_alive():
            raise RuntimeError('Manus receiver did not stop')
