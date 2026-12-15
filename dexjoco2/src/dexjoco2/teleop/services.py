"""Local service readiness, log readers and owned-process shutdown."""
from collections import deque
from dataclasses import dataclass
import errno
import os
from pathlib import Path
import pty
import shutil
import signal
import socket
import subprocess
import threading
import time


def say(message):
    print(message, flush=True)


@dataclass(frozen=True)
class Service:
    name: str
    command: list[str]
    cwd: Path
    terminal: bool = False
    port: int | None = None
    marker: str | None = None
    sdk_root: Path | None = None

    def working_directory(self, log_dir):
        # The vendor algorithm writes logs relative to its working directory.
        return log_dir if self.name == 'retarget' else self.cwd


class ManagedProcess:
    def __init__(self, service, log_dir):
        self.service = service
        self.log_path = log_dir / f'{service.name}.log'
        self.log = self.log_path.open('wb')
        self.tail = deque(maxlen=15)
        self.ready = threading.Event()
        self.read_error = None
        self.master = None
        slave = None
        env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1')
        if service.sdk_root is not None:
            env['DEXJOCO2_SDK_ROOT'] = str(service.sdk_root)
        if service.name == 'retarget':
            env.update(MPLBACKEND='Agg', MPLCONFIGDIR=str(log_dir / 'matplotlib'))
        try:
            if service.terminal:
                self.master, slave = pty.openpty()
            # Vendor logs are relative to cwd; keep retarget logs in this run.
            cwd = service.working_directory(log_dir)
            self.process = subprocess.Popen(service.command, cwd=cwd, env=env,
                stdin=slave if slave is not None else subprocess.DEVNULL,
                stdout=slave if slave is not None else subprocess.PIPE,
                stderr=subprocess.STDOUT, start_new_session=True)
        except BaseException:
            if self.master is not None:
                os.close(self.master)
            self.log.close()
            raise
        finally:
            if slave is not None:
                os.close(slave)
        self.reader = threading.Thread(target=self._read, name=f'{service.name}-log', daemon=True)
        self.reader.start()

    def _line(self, line):
        text = line.decode('utf-8', errors='replace').rstrip('\r')
        self.tail.append(text)
        if self.service.marker and self.service.marker in text:
            self.ready.set()
        if text.startswith(('COLLECTION_', 'TELEOP_MODE ', 'TELEOP_READY ', 'VIVE_STATUS ')):
            say(f'[{self.service.name}] {text}')

    def _read(self):
        fd = self.master if self.master is not None else self.process.stdout.fileno()
        pending = b''
        try:
            while True:
                try:
                    chunk = os.read(fd, 65536)
                except OSError as exc:
                    if self.master is not None and exc.errno == errno.EIO:
                        break  # PTY peer closed normally.
                    raise
                if not chunk:
                    break
                self.log.write(chunk)
                self.log.flush()
                pending += chunk
                while b'\n' in pending:
                    line, pending = pending.split(b'\n', 1)
                    self._line(line)
                if len(pending) > 65536:
                    self._line(pending)
                    pending = b''
            if pending:
                self._line(pending)
        except Exception as exc:
            self.read_error = exc

    def check(self):
        code = self.process.poll()
        if code is not None:
            raise RuntimeError(f'{self.service.name} exited ({code}); log: {self.log_path}\n' + '\n'.join(self.tail))
        if self.read_error:
            raise RuntimeError(f'{self.service.name} log reader failed: {self.read_error}')

    def signal(self, sig):
        try:
            os.killpg(self.process.pid, sig)
        except ProcessLookupError:
            pass

    def alive(self):
        self.process.poll()  # Reap the leader, but still track surviving children.
        try:
            os.killpg(self.process.pid, 0)
            return True
        except ProcessLookupError:
            return False

    def close(self):
        self.reader.join(timeout=2)
        if self.master is not None:
            os.close(self.master)
        elif self.process.stdout is not None:
            self.process.stdout.close()
        if not self.reader.is_alive():
            self.log.close()


def stop_processes(processes, grace=5.):
    """Signal only owned process groups, including vendor multiprocessing workers."""
    for process in reversed(processes):
        if process.master is not None and process.process.poll() is None:
            try:
                os.write(process.master, b' ')  # Vendor's normal shutdown key.
            except OSError:
                pass
        else:
            process.signal(signal.SIGINT)
    for sig, seconds in ((None, grace), (signal.SIGTERM, 2.), (signal.SIGKILL, 2.)):
        if sig is not None:
            for process in processes:
                process.signal(sig)
        deadline = time.monotonic() + seconds
        while any(p.alive() for p in processes) and time.monotonic() < deadline:
            time.sleep(.05)
        if not any(p.alive() for p in processes):
            break
    for process in processes:
        try:
            process.process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass
        process.close()


def check_ports(collection_args):
    ports = [(socket.SOCK_STREAM, 2044), (socket.SOCK_STREAM, 6668), (socket.SOCK_DGRAM, 5012)]
    tactile = True
    for argument in collection_args:
        if argument in ('--tactile', '--no-tactile'):
            tactile = argument == '--tactile'
    if tactile and '--no-haptics' not in collection_args:
        ports.append((socket.SOCK_STREAM, 2045))
    for kind, port in ports:
        check_port(kind, port)


def check_port(kind, port):
    with socket.socket(socket.AF_INET, kind) as sock:
        if kind == socket.SOCK_STREAM:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(('0.0.0.0', port))
        except OSError as exc:
            raise RuntimeError(f'Port {port} unavailable. Close the existing service before launching; '
                               'existing processes will not be terminated.') from exc


def tcp_ready(port):
    try:
        with socket.create_connection(('127.0.0.1', port), timeout=.1):
            return True
    except OSError:
        return False


def steamvr_running():
    try:
        result = subprocess.run(['pgrep', '-x', 'vrserver'], stdout=subprocess.DEVNULL)
    except FileNotFoundError as exc:
        raise RuntimeError('Install procps to check for a running SteamVR server.') from exc
    if result.returncode not in (0, 1):
        raise RuntimeError(f'Cannot check for SteamVR (pgrep exited with {result.returncode})')
    return result.returncode == 0


def request_steamvr(log_dir):
    if steamvr_running():
        say('[steamvr] Using existing SteamVR runtime')
        return
    steam = shutil.which('steam')
    if steam is None:
        raise RuntimeError('Steam not found. Install/start SteamVR, or use --no-steamvr with an existing runtime.')
    say('[steamvr] Requesting SteamVR startup')
    # Steam is a shared desktop application, not an owned collection worker.
    # This request may hand off to an already running Steam client.
    with (log_dir / 'steamvr.log').open('wb') as log:
        process = subprocess.Popen([steam, '-applaunch', '250820'], stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    threading.Thread(target=process.wait, name='steam-request', daemon=True).start()


def supervise(plan, log_dir, timeout, stop):
    owned = []
    try:
        # Start all input processes so SteamVR initialization and model loading
        # overlap. Readiness means the service is up, not that both hands exist.
        for service in plan[:-1]:
            if stop.is_set():
                return 130
            process = ManagedProcess(service, log_dir)
            owned.append(process)
            say(f'[{service.name}] Started pid={process.process.pid}; log={process.log_path}')
        deadline = time.monotonic() + timeout
        pending = list(owned)
        while pending:
            if stop.is_set():
                return 130
            for process in owned:
                process.check()
            for process in pending[:]:
                service = process.service
                if (service.port is not None and tcp_ready(service.port)) or process.ready.is_set():
                    say(f'[{service.name}] Service ready')
                    pending.remove(process)
            if pending and time.monotonic() >= deadline:
                raise RuntimeError('Input service startup timed out: ' + ', '.join(p.service.name for p in pending)
                                   + f'; inspect logs in {log_dir}')
            stop.wait(.1)
        if stop.is_set():
            return 130
        collector = ManagedProcess(plan[-1], log_dir)
        owned.append(collector)
        say(f'[collection] Opening task scene; log={collector.log_path}')
        say('Press ; in Isaac to record, R to discard/reset. Ctrl+C here stops this session.')
        while not stop.wait(.1):
            code = collector.process.poll()
            if code is not None:
                if code:
                    collector.check()
                return code
            for process in owned[:-1]:
                process.check()
            if collector.read_error:
                raise RuntimeError(f'collection log reader failed: {collector.read_error}')
        return 130
    finally:
        say('[launcher] Stopping owned collection and input processes')
        stop_processes(owned)

