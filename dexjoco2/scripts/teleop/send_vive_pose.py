#!/usr/bin/env python3
"""Stream valid Vive tracker poses to DexJoCo2 over UDP.

Task-independent input service beside SteamVR. Each configured side publishes
its current pose or an all-NaN slot when disconnected/invalid. A missing left
tracker never blocks the right. Serial bindings survive disconnection and
OpenVR index changes; no task registry is imported.

Reads each tracker's 3x4 device->absolute pose matrix and sends it as raw
float64 bytes (96 bytes; 192 for two trackers) over UDP to 127.0.0.1:5012.

    python scripts/teleop/send_vive_pose.py --list-devices
    python scripts/teleop/send_vive_pose.py --two-trackers --quiet
"""

from __future__ import annotations

import argparse
import socket
import sys
import time
from dataclasses import dataclass

import numpy as np

try:
    import openvr
except ImportError as exc:  # pragma: no cover - runtime dependency
    raise SystemExit(
        "openvr is not installed. Activate dexjoco2 and run "
        "`python -m pip install openvr==2.12.1401` on the SteamVR machine."
    ) from exc


TRACKING_UNIVERSES = {
    "standing": openvr.TrackingUniverseStanding,
    "seated": openvr.TrackingUniverseSeated,
    "raw": openvr.TrackingUniverseRawAndUncalibrated,
}

DEVICE_CLASSES = {
    openvr.TrackedDeviceClass_Controller: "controller",
    openvr.TrackedDeviceClass_GenericTracker: "tracker",
    openvr.TrackedDeviceClass_HMD: "hmd",
    openvr.TrackedDeviceClass_TrackingReference: "tracking_reference",
}


@dataclass(frozen=True)
class DeviceInfo:
    index: int
    serial: str
    model: str
    device_class: str


def _format_pose_line(pose: np.ndarray) -> str:
    flat = pose.reshape(-1)
    values = " ".join(f"{value: .6f}" for value in flat)
    return f"pose(3x4): {values}"


def _format_dual_pose_line(primary_pose: np.ndarray, secondary_pose: np.ndarray) -> str:
    primary_values = " ".join(f"{value: .6f}" for value in primary_pose.reshape(-1))
    secondary_values = " ".join(f"{value: .6f}" for value in secondary_pose.reshape(-1))
    return f"T1: {primary_values} | T2: {secondary_values}"


def _normalize_property(value) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _get_pose_batch(vr_system, universe: int):
    return vr_system.getDeviceToAbsoluteTrackingPose(
        universe, 0, openvr.k_unMaxTrackedDeviceCount
    )


def _matrix34_to_numpy(matrix34) -> np.ndarray:
    if hasattr(matrix34, "m"):
        return np.asarray(matrix34.m, dtype=np.float64).reshape(3, 4)
    raw = np.array(matrix34)
    if raw.dtype.names and "m" in raw.dtype.names:
        return np.asarray(raw["m"], dtype=np.float64).reshape(3, 4)
    return np.asarray(raw, dtype=np.float64).reshape(3, 4)


def discover_devices(vr_system, universe: int, poses=None) -> list[DeviceInfo]:
    poses = _get_pose_batch(vr_system, universe) if poses is None else poses
    devices = []
    for index in range(openvr.k_unMaxTrackedDeviceCount):
        if not poses[index].bDeviceIsConnected:
            continue
        device_class_id = vr_system.getTrackedDeviceClass(index)
        device_class = DEVICE_CLASSES.get(device_class_id, f"class_{device_class_id}")
        try:
            serial = _normalize_property(
                vr_system.getStringTrackedDeviceProperty(index, openvr.Prop_SerialNumber_String)
            )
            model = _normalize_property(
                vr_system.getStringTrackedDeviceProperty(index, openvr.Prop_ModelNumber_String)
            )
        except openvr.error_code.TrackedPropertyError:
            # A device can disconnect between the pose query and identity read.
            # Skip this sample; never stop publishing the other side.
            continue
        devices.append(
            DeviceInfo(
                index=index,
                serial=serial,
                model=model,
                device_class=device_class,
            )
        )
    return devices


def select_device(
    devices: list[DeviceInfo],
    device_index: int | None,
    serial_contains: str | None,
    excluded_indices: set[int] | None = None,
) -> DeviceInfo | None:
    excluded_indices = excluded_indices or set()
    if device_index is not None:
        for device in devices:
            if device.index == device_index and device.index not in excluded_indices:
                return device
        return None

    if serial_contains:
        serial_query = serial_contains.lower()
        matches = [
            d
            for d in devices
            if serial_query in d.serial.lower() and d.index not in excluded_indices
        ]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous tracker serial {serial_contains!r}; use a unique serial")
        return matches[0] if matches else None

    for device in devices:
        if device.device_class == "tracker" and device.index not in excluded_indices:
            return device

    return None


@dataclass
class TrackerBinding:
    device_index: int | None
    serial_contains: str | None
    serial: str | None = None

    @property
    def explicit(self):
        return self.device_index is not None or bool(self.serial_contains) or self.serial is not None

    def resolve(self, devices, excluded_indices):
        if self.serial is not None:
            return next((d for d in devices if d.serial == self.serial
                         and d.index not in excluded_indices), None)
        device = select_device(devices, self.device_index, self.serial_contains, excluded_indices)
        if device is not None:
            self.serial = device.serial
        return device


def read_pose_matrix(vr_system, universe: int, device_index: int, poses=None) -> np.ndarray | None:
    poses = _get_pose_batch(vr_system, universe) if poses is None else poses
    tracked_pose = poses[device_index]
    if not tracked_pose.bPoseIsValid or not tracked_pose.bDeviceIsConnected:
        return None
    pose = _matrix34_to_numpy(tracked_pose.mDeviceToAbsoluteTracking)
    if not np.isfinite(pose).all():
        return None
    return pose


def tracker_bindings(args):
    """Hardware identities only; configured devices may be powered off."""
    if args.device_index is not None and args.serial_contains:
        raise ValueError('Choose either the right device index or serial')
    if args.second_device_index is not None and args.second_serial_contains:
        raise ValueError('Choose either the left device index or serial')
    if args.device_index is not None and args.device_index == args.second_device_index:
        raise ValueError('Right and left tracker indices must differ')
    if args.serial_contains and args.serial_contains == args.second_serial_contains:
        raise ValueError('Right and left tracker serial selectors must differ')
    bindings = {'right': TrackerBinding(args.device_index, args.serial_contains)}
    if args.two_trackers or args.second_device_index is not None or args.second_serial_contains:
        bindings['left'] = TrackerBinding(args.second_device_index, args.second_serial_contains)
    return bindings


def sample_trackers(vr_system, universe, bindings):
    """One OpenVR sample for both sides; never reuse a previous valid pose."""
    poses = _get_pose_batch(vr_system, universe)
    devices = discover_devices(vr_system, universe, poses)
    # Resolve known identities before automatic slots, so an offline right
    # device cannot cause the explicitly bound left device to be assigned right.
    selected, used = {}, set()
    for side in sorted(bindings, key=lambda s: not bindings[s].explicit):
        selected[side] = bindings[side].resolve(devices, used)
        if selected[side] is not None:
            used.add(selected[side].index)
    result = {}
    for side in bindings:  # Wire order stays right, left even when only left is online.
        device = selected[side]
        pose = read_pose_matrix(vr_system, universe, device.index, poses) if device else None
        result[side] = pose if pose is not None else np.full((3, 4), np.nan)
    return result


def initialize_openvr(timeout):
    """Allow a launcher to start SteamVR concurrently; no tracker is required."""
    if not np.isfinite(timeout) or timeout < 0:
        raise ValueError('startup-timeout must be nonnegative and finite')
    deadline = time.monotonic() + timeout
    waiting = False
    while True:
        try:
            return openvr.init(openvr.VRApplication_Other)
        except openvr.error_code.InitError as exc:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(f'SteamVR initialization failed: {exc}') from exc
            if not waiting:
                print(f'Waiting up to {timeout:g}s for SteamVR: {exc}', flush=True)
                waiting = True
            time.sleep(min(.25, remaining))


def stream_pose(args) -> int:
    if not np.isfinite(args.frequency) or args.frequency <= 0:
        raise ValueError('frequency must be positive and finite')
    bindings = tracker_bindings(args)
    interval = 1.0 / args.frequency
    universe = TRACKING_UNIVERSES[args.tracking_universe]
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    initialized = False
    try:
        initialize_openvr(args.startup_timeout)
        initialized = True
        vr_system = openvr.VRSystem()
        if args.list_devices:
            devices = discover_devices(vr_system, universe)
            if not devices:
                print('No tracked devices found.')
            for device in devices:
                print(f'index={device.index} class={device.device_class} '
                      f'serial={device.serial} model={device.model}')
            return 0

        print(f'Streaming Vive slots {",".join(bindings)} to {args.host}:{args.port} '
              f'at {args.frequency:.1f} Hz; offline slots are NaN. Press Ctrl+C to stop.', flush=True)
        previous_status = None
        while True:
            tick_start = time.monotonic()
            poses = sample_trackers(vr_system, universe, bindings)
            packet = np.stack(list(poses.values())).astype(np.float64).tobytes()
            sock.sendto(packet, (args.host, args.port))
            status = tuple((side, bindings[side].serial, bool(np.isfinite(pose).all()))
                           for side, pose in poses.items())
            if status != previous_status:
                print('VIVE_STATUS ' + ' | '.join(
                    f'{side} serial={serial or "unbound"} {"tracking" if valid else "offline/invalid"}'
                    for side, serial, valid in status), flush=True)
                previous_status = status
            if not args.quiet:
                line = (_format_dual_pose_line(poses['right'], poses['left']) if 'left' in poses
                        else _format_pose_line(poses['right']))
                print('\r' + line, end='', flush=True)
            sleep_s = interval - (time.monotonic() - tick_start)
            if sleep_s > 0:
                time.sleep(sleep_s)
    except KeyboardInterrupt:
        print('\nStopped streaming Vive pose.')
        return 0
    finally:
        sock.close()
        if initialized:
            openvr.shutdown()


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stream Vive tracker poses to DexJoCo2 over UDP."
    )
    parser.add_argument("--host", default="127.0.0.1", help="UDP target host")
    parser.add_argument(
        "--port", type=int, default=5012, help="UDP target port for tracker pose"
    )
    parser.add_argument(
        "--frequency", type=float, default=90.0, help="Streaming frequency in Hz"
    )
    parser.add_argument(
        "--startup-timeout", type=float, default=0.,
        help="Seconds to retry SteamVR initialization (does not wait for trackers)",
    )
    parser.add_argument(
        "--tracking-universe",
        choices=sorted(TRACKING_UNIVERSES),
        default="standing",
        help="OpenVR tracking universe",
    )
    parser.add_argument(
        "--device-index",
        type=int,
        default=None,
        help="Initial right tracker index; bind its serial once discovered",
    )
    parser.add_argument(
        "--serial-contains",
        default=None,
        help="Unique right tracker serial substring; wait if powered off",
    )
    parser.add_argument(
        "--two-trackers",
        action="store_true",
        help="Publish right and left slots; either tracker may be powered off",
    )
    parser.add_argument(
        "--second-device-index",
        type=int,
        default=None,
        help="Initial left tracker index; bind its serial once discovered",
    )
    parser.add_argument(
        "--second-serial-contains",
        default=None,
        help="Unique left tracker serial substring; may remain powered off",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="Print available OpenVR devices and exit",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Disable live pose printing while streaming",
    )
    return parser


def main() -> int:
    parser = build_argparser()
    args = parser.parse_args()
    try:
        return stream_pose(args)
    except ValueError as exc:
        parser.error(str(exc))
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
