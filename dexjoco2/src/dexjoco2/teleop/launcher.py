"""Configure and launch local teleop services and task collection."""
from __future__ import annotations
import argparse
from datetime import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import shlex
import signal
import sys
import tempfile
import threading
import tomllib
import uuid

from dexjoco2.paths import resource_root, source_root, output_root, sdk_root
from dexjoco2.tasks import TASK_MAPPING
from dexjoco2.teleop.retarget_manus import validate_include
from dexjoco2.teleop.services import Service, say, check_ports, request_steamvr, supervise


def environment_python(name):
    """Find sibling Conda environments without activating a shell."""
    executable = Path(sys.executable).resolve()
    candidates = [executable.parent.parent.parent / name / 'bin/python',
                  executable.parent.parent / 'envs' / name / 'bin/python',
                  Path.home() / 'miniconda3/envs' / name / 'bin/python',
                  Path.home() / 'anaconda3/envs' / name / 'bin/python']
    return next((p for p in candidates if p.is_file()), candidates[2])


def resolve_path(value, base):
    path = Path(value).expanduser()
    # Resolving a venv's Python symlink would select its base environment.
    return Path(os.path.abspath(base / path))


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--task', required=True, choices=tuple(TASK_MAPPING))
    parser.add_argument('--config', type=Path, help='Local TOML; default: <repo>/teleop.local.toml if present')
    parser.add_argument('--isaac-python', type=Path)
    parser.add_argument('--retarget-python', type=Path)
    parser.add_argument('--sdk-root', type=Path)
    parser.add_argument('--right-serial', help='Unique right tracker serial substring')
    parser.add_argument('--left-serial', help='Unique left tracker serial substring; device may be powered off')
    parser.add_argument('--no-steamvr', action='store_true', help='Do not request SteamVR startup')
    parser.add_argument('--startup-timeout', type=float, default=60., help='Seconds to wait for each input service')
    parser.add_argument('--log-root', type=Path, default=output_root() / 'launcher')
    parser.add_argument('--dry-run', action='store_true', help='Validate paths and print commands without launching anything')
    return parser


def make_plan(args, collection_args):
    root = source_root() or resource_root()
    for script in ('collect_data.py', 'teleop/send_vive_pose.py', 'teleop/start_manus.py'):
        if not (root / 'scripts' / script).is_file():
            raise ValueError(f'Collection launcher requires the source scripts: {root / "scripts" / script}')
    config_path = args.config or root / 'teleop.local.toml'
    config = {}
    if args.config is not None or config_path.exists():
        with config_path.open('rb') as stream:
            config = tomllib.load(stream)
    if set(config) - {'paths', 'vive'}:
        raise ValueError('Config supports only [paths] and [vive]')
    paths, vive = config.get('paths', {}), config.get('vive', {})
    if (not isinstance(paths, dict) or not isinstance(vive, dict)
            or set(paths) - {'isaac_python', 'retarget_python', 'sdk_root'}
            or set(vive) - {'right_serial', 'left_serial'}):
        raise ValueError('Unknown configuration key; see scripts/teleop/teleop.example.toml')
    defaults = dict(isaac_python=Path(sys.executable),
                    retarget_python=environment_python('sharpa_retarget'),
                    sdk_root=sdk_root())
    selected = {}
    for key, default in defaults.items():
        override = getattr(args, key)
        value = override if override is not None else paths.get(key, default)
        if not isinstance(value, (str, Path)):
            raise ValueError(f'{key} must be a filesystem path')
        selected[key] = resolve_path(value, Path.cwd() if override is not None else config_path.resolve().parent)
    isaac, retarget, sdk = (selected[k] for k in ('isaac_python', 'retarget_python', 'sdk_root'))
    client = sdk / 'client'
    proto = client / 'third_party/protobuf/src'
    include = validate_include(sdk / 'retargeting_alg_release_V5.0/include')
    # The release ZIP ships the client sources. start_manus builds into outputs/.
    for path in (isaac, retarget, client / 'SharpaManusClient.cpp',
                 client / 'ManusSDK/lib/libManusSDK_Integrated.so', proto / '.libs/libprotobuf.a',
                 proto / 'protoc', include / 'proto_hand/sharpa_hand.proto'):
        if not path.is_file():
            raise ValueError(f'Missing file: {path}; configure paths in {config_path}')
    for path in (isaac, retarget, proto / 'protoc'):
        if not os.access(path, os.X_OK):
            raise ValueError(f'Not executable: {path}')
    if not math.isfinite(args.startup_timeout) or args.startup_timeout <= 0:
        raise ValueError('startup-timeout must be positive and finite')
    # The vendor client has a fixed local raw-mocap endpoint. Prevent forwarding
    # endpoint overrides that would silently disconnect these managed services.
    managed = {'--hand-address', '--mocap-address', '--vive-host', '--vive-port', '--haptic-address'}
    if any(arg.split('=', 1)[0] in managed for arg in collection_args):
        raise ValueError('This launcher manages local input endpoints; use collect_data.py for custom network setups')
    right = args.right_serial if args.right_serial is not None else vive.get('right_serial')
    left = args.left_serial if args.left_serial is not None else vive.get('left_serial')
    for value in (right, left):
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError('Tracker serial selectors must be nonempty strings')
    if right and left and right.casefold() == left.casefold():
        raise ValueError('Right and left tracker serial selectors must differ')
    # Always publish both hardware slots, regardless of the task. An offline
    # left slot is normal; only the collector knows which side is required.
    vive_command = [str(isaac), '-u', str(root / 'scripts/teleop/send_vive_pose.py'), '--two-trackers', '--quiet',
                    '--startup-timeout', str(args.startup_timeout)]
    for flag, value in (('--serial-contains', right), ('--second-serial-contains', left)):
        if value:
            vive_command.extend((flag, value))
    return [Service('manus', [str(isaac), '-u', str(root / 'scripts/teleop/start_manus.py'),
                             '--sdk-root', str(sdk)], client, terminal=True, port=2044),
            Service('retarget', [str(retarget), '-B', '-u', '-m', 'dexjoco2.teleop.retarget_manus',
                                '--include-dir', str(include),
                                '-mocap_address', 'tcp://127.0.0.1:2044',
                                '-hand_action_address', 'tcp://127.0.0.1:6668'], root, port=6668),
            Service('vive', vive_command, root, marker='Streaming Vive slots'),
            Service('collection', [str(isaac), '-u', str(root / 'scripts/collect_data.py'),
                                   '--task', args.task, *collection_args], root, sdk_root=sdk)]


def main(argv=None):
    parser = build_parser()
    args, remaining = parser.parse_known_args(argv)
    if remaining[:1] == ['--']:
        remaining = remaining[1:]
    try:
        plan = make_plan(args, remaining)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.dry_run:
        for service in plan:
            say(f'{service.name}: {shlex.join(service.command)}')
            say(f'  cwd={service.working_directory("<run-log-directory>")}; PTY={service.terminal}')
        return 0
    stop = threading.Event()
    previous = {sig: signal.signal(sig, lambda *_: stop.set())
                for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    # Host-wide lock also covers launches from different worktrees.
    lock_path = Path(tempfile.gettempdir()) / f'dexjoco2-collection-{os.getuid()}.lock'
    log_dir = None
    try:
        with lock_path.open('a+') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError('Another collection launcher is active on this machine') from exc
            check_ports(remaining)
            log_dir = args.log_root.expanduser().resolve() / (
                datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6])
            log_dir.mkdir(parents=True)
            (log_dir / 'launch.json').write_text(json.dumps(dict(task=args.task,
                processes=[dict(name=s.name, command=s.command, cwd=str(s.working_directory(log_dir)),
                                pty=s.terminal) for s in plan]), indent=2) + '\n')
            say(f'[launcher] Task={args.task}; logs={log_dir}')
            if not args.no_steamvr:
                request_steamvr(log_dir)
            return supervise(plan, log_dir, args.startup_timeout, stop)
    except (OSError, RuntimeError) as exc:
        say(f'[launcher] ERROR: {exc}')
        return 1
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        if log_dir:
            say(f'[launcher] Logs retained: {log_dir}')

