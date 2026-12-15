"""Receive Vive tracker poses (UDP) and map relative motion to canonical wrists.

The sender (scripts/teleop/send_vive_pose.py, on the SteamVR host) streams each tracker's
3x4 device->absolute pose as raw float64 bytes to 127.0.0.1:5012. Here we:

  * DualViveTrackerReceiver — a background UDP thread supporting the active
    task sides, with packet validation and a receive-time watchdog. Right-only
    tasks accept either a single-tracker packet or the right slot of a pair.
  * DeltaPoseMapper — on enable() latch the tracker and measured canonical
    wrist poses and the tracker-to-wrist axis mapping C. For the tracker-local
    delta (d, R), use wrist-local (pose_scale * C @ d, C @ R @ C.T).
    Return a world canonical-wrist (pos, quat_wxyz), ready for pose filtering
    and wrist IK. Pure input rotation keeps the wrist target origin fixed.
    Tracker mounting axes still need to be checked on hardware: latching
    establishes relative origins, not an anatomical tracker-to-human-wrist calibration.
"""

from __future__ import annotations

import socket
import threading
import time
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from scipy.spatial.transform import Rotation as R
from dexjoco2.control.actions import SIDES
from dexjoco2.control.hand import checked_active_sides

VIVE_UDP_HOST = "127.0.0.1"
VIVE_UDP_PORT = 5012
DEFAULT_POSE_SCALE = 1.5  # DexJoCo's translation gain on tracker motion


def quat_wxyz_from_matrix(matrix: np.ndarray) -> np.ndarray:
    """3x3 rotation -> wxyz quaternion (opspace's orientation convention)."""
    q_xyzw = R.from_matrix(matrix).as_quat()
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)


def validate_pose(pose):
    pose = np.asarray(pose, dtype=np.float64)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError('Pose must be a finite 4x4 matrix')
    rotation = pose[:3, :3]
    if (not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6, rtol=0)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3, rtol=0)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-3, rtol=0)):
        raise ValueError('Invalid rigid transform')
    return pose


@dataclass(frozen=True)
class ViveSnapshot:
    poses: object = None
    receive_time: float = 0.0
    error: str = ''

    def status(self, now, timeout, required_sides=SIDES):
        if self.error:
            return f'Invalid Vive input: {self.error}'
        if self.poses is None or any(side not in self.poses for side in required_sides):
            return 'Waiting for Vive trackers: ' + ', '.join(required_sides)
        if now - self.receive_time > timeout:
            return 'Vive timeout'
        return 'Ready'


def parse_dual_pose(payload, receive_time, required_sides=SIDES):
    """Right 3x4 then optional left 3x4, float64; never mirror one tracker."""
    required_sides = checked_active_sides(required_sides)
    sizes = (96, 192) if required_sides == ('right',) else (192,)
    if len(payload) not in sizes:
        raise ValueError(f'Expected {sizes} bytes for {required_sides}; single tracker is not mirrored')
    array = np.frombuffer(payload, dtype=np.float64).reshape(-1, 3, 4)
    poses = {}
    for side, values in zip(SIDES, array):
        pose = np.eye(4)
        pose[:3] = values
        try:
            validate_pose(pose)
        except ValueError:
            if side in required_sides:
                raise
            continue
        pose.setflags(write=False)
        poses[side] = pose
    return ViveSnapshot(MappingProxyType(poses), receive_time)


class DualViveTrackerReceiver:
    """Task-required poses with receive-time watchdog; never mirror a tracker."""
    def __init__(self, host=VIVE_UDP_HOST, port=VIVE_UDP_PORT, *, required_sides=SIDES):
        self.required_sides = checked_active_sides(required_sides)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self._sock.bind((host, port))
            self._sock.settimeout(0.2)
        except Exception:
            self._sock.close()
            raise
        self._lock = threading.Lock()
        self._snapshot = ViveSnapshot()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._recv_loop, name='vive-input', daemon=True)
        self._thread.start()

    def _recv_loop(self):
        while not self._stop.is_set():
            try:
                payload, _ = self._sock.recvfrom(4096)
                try:
                    snapshot = parse_dual_pose(payload, time.monotonic(), self.required_sides)
                except ValueError as exc:
                    previous = self.snapshot()
                    snapshot = ViveSnapshot(previous.poses, previous.receive_time, str(exc))
                with self._lock:
                    self._snapshot = snapshot
            except socket.timeout:
                continue
            except OSError as exc:
                if not self._stop.is_set():
                    with self._lock:
                        self._snapshot = ViveSnapshot(error=f'Receiver stopped: {exc}')
                break

    def snapshot(self):
        with self._lock:
            return self._snapshot

    def latest(self, side):
        snapshot = self.snapshot()
        return snapshot.poses[side].copy() if snapshot.poses and side in snapshot.poses else np.eye(4)

    def has_data(self, side='right'):
        snapshot = self.snapshot()
        return snapshot.poses is not None and side in snapshot.poses and not snapshot.error

    def close(self):
        self._stop.set()
        self._sock.close()
        self._thread.join(timeout=1.0)
        if self._thread.is_alive():
            raise RuntimeError('Vive receiver did not stop')


class DeltaPoseMapper:
    """Map tracker-local motion to a wrist target with an explicit axis map.

    C maps tracker-local vectors into canonical-wrist coordinates at engagement.
    The session derives C from the live mount to retain the established input
    axes. Only translation is scaled; rotation is about the wrist origin.
    C has no positional offset: conjugating by the full mount would move the
    rotation center back to link7.
    """

    def __init__(self, pose_scale: float = DEFAULT_POSE_SCALE):
        if not np.isfinite(pose_scale) or pose_scale <= 0:
            raise ValueError('pose_scale must be positive and finite')
        self.pose_scale = pose_scale
        self._tracker_start: np.ndarray | None = None
        self._wrist_start: np.ndarray | None = None
        self._wrist_from_tracker_axes: np.ndarray | None = None

    @property
    def enabled(self) -> bool:
        return self._tracker_start is not None and self._wrist_start is not None

    def enable(self, tracker_now: np.ndarray, wrist_start: np.ndarray, *,
               wrist_from_tracker_axes: np.ndarray) -> None:
        """Latch the tracker and measured world canonical wrist at engagement."""
        tracker = validate_pose(tracker_now).copy()
        wrist = validate_pose(wrist_start).copy()
        axes = np.asarray(wrist_from_tracker_axes, dtype=np.float64)
        if (axes.shape != (3, 3) or not np.isfinite(axes).all()
                or not np.allclose(axes.T @ axes, np.eye(3), atol=1e-6, rtol=0)
                or not np.isclose(np.linalg.det(axes), 1, atol=1e-6, rtol=0)):
            raise ValueError('Tracker-to-wrist axes must be a proper 3x3 rotation')
        self._tracker_start, self._wrist_start = tracker, wrist
        self._wrist_from_tracker_axes = axes.copy()

    def disable(self) -> None:
        self._tracker_start = None
        self._wrist_start = None
        self._wrist_from_tracker_axes = None

    def metadata(self):
        """Snapshot the latched tracker-to-wrist mapping, without exposing buffers."""
        return dict(pose_scale=self.pose_scale, enabled=self.enabled,
                    tracker_start=self._tracker_start.tolist() if self.enabled else None,
                    world_from_wrist_start=self._wrist_start.tolist() if self.enabled else None,
                    wrist_from_tracker_axes=self._wrist_from_tracker_axes.tolist() if self.enabled else None)

    def target(self, tracker_now: np.ndarray):
        """Map the current tracker pose to (pos, quat_wxyz), or None if disabled."""
        if not self.enabled:
            return None
        validate_pose(tracker_now)
        try:
            tracker_delta = np.linalg.inv(self._tracker_start) @ tracker_now
        except np.linalg.LinAlgError:
            return None
        axes = self._wrist_from_tracker_axes
        wrist_delta = np.eye(4)
        wrist_delta[:3, 3] = self.pose_scale * (axes @ tracker_delta[:3, 3])
        wrist_delta[:3, :3] = axes @ tracker_delta[:3, :3] @ axes.T
        target_pose = self._wrist_start @ wrist_delta
        return target_pose[:3, 3].copy(), quat_wxyz_from_matrix(target_pose[:3, :3])
