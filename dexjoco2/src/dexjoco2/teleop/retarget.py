"""SDK optimizer adapter: each submitted job retains its immutable raw input.

No Isaac or vendor imports here, so the association logic is testable independently.
Only one job per side is in flight; new input replaces pending (unsubmitted) input.
"""
from dataclasses import dataclass
from functools import lru_cache
import time
import uuid
import queue
import signal
import subprocess
from types import SimpleNamespace

import numpy as np

from dexjoco2.protocols.proto import action_source_pb2 as provenance_pb

from dexjoco2.protocols.manus import MAX_RAW_BYTES, raw_poses


def _completion_worker(hand_type, shm_name, input_lock, result_lock, control_queue,
                       result_queue, filter_alpha, hand_serial):
    """Publish the worker's completed object, never the SDK's shared input index.

    SDK 1.2 get_result() reads frame_index from the INPUT slot, which changes
    before optimization finishes. Hook the result write inside each child while
    retaining the unmodified vendor optimizer, filtering and worker lifecycle.
    """
    # The parent handles Ctrl-C and asks the SDK workers to stop through queues.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    import hand_retargeting_optimizer as sdk
    original = sdk.SharedMemoryManager.write_result

    def completed(memory, result):
        original(memory, result)
        result_queue.put(('completed', int(result.frame_index),
                          np.array(result.filtered_angles, copy=True), bool(result.success),
                          time.monotonic_ns()))

    sdk.SharedMemoryManager.write_result = completed
    sdk.optimization_worker_multiprocess(hand_type, shm_name, input_lock, result_lock,
                                         control_queue, result_queue, filter_alpha, hand_serial)


class SDKResultManager:
    """Transport completed results through the SDK's existing per-hand queues."""
    def __init__(self, models, filter_alpha):
        import hand_retargeting_optimizer as sdk
        self.sdk = sdk
        self.manager = sdk.MultiprocessOptimizationManager(models, filter_alpha=filter_alpha, hand_serial='WAVE')

    def start(self):
        original = self.sdk.optimization_worker_multiprocess
        self.sdk.optimization_worker_multiprocess = _completion_worker
        try:
            self.manager.start()
        finally:
            self.sdk.optimization_worker_multiprocess = original

    def update_process_keypoints(self, side, poses, seq):
        return self.manager.update_process_keypoints(side, poses, seq)

    def get_result(self, side):
        for process in self.manager.processes:
            if process.exitcode is not None:
                raise RuntimeError(f'Optimizer worker exited: {process.exitcode}')
        messages = self.manager.result_queues[side]
        latest = None
        while True:
            try:
                message = messages.get_nowait()
            except queue.Empty:
                return latest
            if isinstance(message, str):  # SDK worker startup/status notifications.
                continue
            tag, seq, angles, success, completed_ns = message
            if tag != 'completed' or not success:
                raise RuntimeError(f'{side}: optimizer did not complete successfully')
            latest = SimpleNamespace(frame_index=seq, filtered_angles=angles, completed_ns=completed_ns)

    def cleanup(self):
        self.manager.cleanup()


@lru_cache(maxsize=1)
def clock_id():
    """Linux boot UUID identifies the monotonic clock shared by local processes."""
    try:
        boot_id = subprocess.check_output(['sysctl', '-n', 'kernel.random.boot_id'], text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError('Cannot read the Linux boot ID. Check that sysctl from procps is on PATH.') from exc
    return uuid.UUID(boot_id.strip()).bytes


@dataclass(frozen=True)
class InputFrame:
    seq: int
    ingress_ns: int
    payload: bytes
    poses: object


class TrackedRetargeter:
    def __init__(self, manager, models, pb, *, filter_alpha=1.0):
        self.manager, self.models, self.pb = manager, models, pb
        self.filter_alpha = filter_alpha
        self.session_id, self.clock_id = uuid.uuid4().bytes, clock_id()
        self.sequence = 0
        self.pending, self.inflight, self.results = {}, {}, {}

    def ingest(self, payload, ingress_ns=None):
        # Assign before validation: rejected raw packets leave gaps, never reused IDs.
        self.sequence += 1
        ingress_ns = time.monotonic_ns() if ingress_ns is None else ingress_ns
        if len(payload) > MAX_RAW_BYTES:
            raise ValueError('Mocap packet exceeds archival size limit')
        message = self.pb.MocapKeypoints.FromString(payload)
        if not 0 <= message.header.stamp.nanosec < 1_000_000_000:
            raise ValueError('Invalid mocap timestamp')
        for side in ('right', 'left'):
            poses = raw_poses(message, side)
            if poses.shape == (25, 7) and np.isfinite(poses).all() and np.any(poses):
                poses.setflags(write=False)
                self.pending[side] = InputFrame(self.sequence, ingress_ns, payload, poses)
            else:
                self.pending.pop(side, None)

    def poll(self):
        """Drain results independently; never label an old result with the latest input."""
        changed = False
        for side in ('right', 'left'):
            result = self.manager.get_result(side)
            if result is not None:
                job = int(result.frame_index)
                previous = self.results.get(side)
                if previous is None or job > previous[0].seq:
                    source = self.inflight.get(side)
                    if source is None or source.seq != job:
                        raise RuntimeError(f'{side}: optimizer returned unknown job {job}')
                    angles = np.array(result.filtered_angles, dtype=float, copy=True)
                    if angles.shape != (len(self.models[side].joint_names),) or not np.isfinite(angles).all():
                        raise ValueError(f'{side}: invalid optimizer output')
                    self.results[side] = (source, angles, result.completed_ns)
                    del self.inflight[side]
                    changed = True
            if side not in self.inflight and side in self.pending:
                source = self.pending[side]
                if self.manager.update_process_keypoints(side, source.poses.copy(), source.seq):
                    self.inflight[side] = self.pending.pop(side)
        return changed

    def payload(self):
        action = self.pb.HandAction()
        wall = time.time_ns()
        action.header.stamp.sec, action.header.stamp.nanosec = divmod(wall, 1_000_000_000)
        action.header.frame_id = 'hand_base'
        extension = provenance_pb.ActionSourceFields()
        origin = extension.provenance
        origin.version = 1
        origin.session_id, origin.clock_id = self.session_id, self.clock_id
        origin.published_ns, origin.filter_alpha = time.monotonic_ns(), self.filter_alpha
        for side, (source, angles, completed) in self.results.items():
            joint = getattr(action, 'joint_' + side)
            joint.name.extend(self.models[side].joint_names)
            joint.position.extend(angles)
            hand = getattr(origin, side)
            hand.source_seq = hand.result_seq = source.seq
            hand.ingress_ns, hand.completed_ns, hand.raw_mocap = source.ingress_ns, completed, source.payload
        return action.SerializeToString() + extension.SerializeToString()
