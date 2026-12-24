"""Evaluator side of the policy protocol. No submitted code is imported here."""

import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
import uuid

from dexjoco2_common import leaderboard
from dexjoco2_common.leaderboard.bundle import PROTOCOL, canonical, parse
from dexjoco2_common.leaderboard.protocol import (
    ASYNC, ASYNC_SETTINGS, end_message, observation_header, reset_message, validate_action, validate_observation,
)
from dexjoco2_common.leaderboard.service import HEADER_LIMIT, hello
from dexjoco2_common.leaderboard.transport import Frames, reap

from .runtime import configure_device

LAUNCH_PATH = "/usr/bin:/bin"


class PolicyError(RuntimeError):
    pass


def has_bubblewrap():
    return shutil.which("bwrap", path=LAUNCH_PATH) is not None


def launch_command(python, script, checkpoint, *, trusted_local, device="cpu", memory_mib=None,
                   api_model=None, api_key_env=None):
    """Return an argv and a fresh environment. No policy access to the worker IPC mount."""
    root = Path(__file__).resolve().parents[2]
    python = Path(python).absolute()
    env = dict(PATH=LAUNCH_PATH, USER="policy", PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
               HF_HUB_OFFLINE="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    if script and checkpoint:
        raise ValueError("Select one policy backend")
    if api_model:
        env["DEXJOCO_API_MODEL"] = api_model
        if api_key_env:
            env["DEXJOCO_API_KEY"] = os.environ[api_key_env]
    if trusted_local:
        env.update(PYTHONPATH=f"{root}/tools:{root}", HOME=os.environ.get("HOME", "/tmp"))
        cmd = [str(python)]
    else:
        env.update(HOME="/tmp", PYTHONPATH="/app:/app/tools")
        cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--cap-drop", "ALL",
               "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib",
               "--symlink", "usr/lib64", "/lib64", "--symlink", "usr/bin", "/bin",
               "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--chdir", "/tmp"]
        if api_model:
            cmd.append("--share-net")
            for path in ("/etc/resolv.conf", "/etc/hosts", "/etc/nsswitch.conf", "/etc/ssl/certs"):
                cmd.extend(["--ro-bind-try", path, path])
        # The Python prefix is an evaluator-selected runtime, never a submitted environment.
        prefix = python.parent.parent
        if prefix != Path("/usr"):
            if python.parent.name != "bin" or not (prefix / "lib").is_dir() or prefix == Path("/"):
                raise ValueError("Use a standalone Python prefix or /usr/bin/python3")
            cmd.extend(["--ro-bind", str(prefix), "/runtime"])
            python = Path("/runtime/bin") / python.name
        src = Path(leaderboard.__file__).parent
        cmd.extend(["--ro-bind", str(src.parent / "__init__.py"), "/app/tools/dexjoco2_common/__init__.py"])
        for path in ("__init__.py", "bundle.py", "protocol.py", "service.py", "sdk.py", "transport.py",
                     "resources/rules.json"):
            cmd.extend(["--ro-bind", str(src / path), f"/app/tools/dexjoco2_common/leaderboard/{path}"])
        if script:
            if script.is_dir():
                cmd.extend(["--ro-bind", str(script), "/project"])
                script = Path("/project/policy.py")
            else:
                cmd.extend(["--ro-bind", str(script), "/app/policy.py"])
                script = Path("/app/policy.py")
        if checkpoint:
            cmd.extend(["--ro-bind", str(checkpoint), "/model",
                        "--ro-bind", str(root / "tools/training"), "/app/tools/training",
                        "--ro-bind", str(root / "tools/leaderboard/lerobot.py"), "/app/adapter.py",
                        "--ro-bind", str(src.parent / "tacmap_image.py"), "/app/tools/dexjoco2_common/tacmap_image.py"])
            checkpoint = "/model"
    configure_device(device, memory_mib, env, cmd, trusted_local)
    if not trusted_local:
        cmd.append(str(python))
    elif script and script.is_dir():
        script = script / "policy.py"
    if checkpoint:
        entry = ["-m", "tools.leaderboard.lerobot"] if trusted_local else ["/app/adapter.py"]
        cmd.extend([*entry, str(checkpoint)])
    elif script:
        cmd.append(str(script))
    else:
        cmd.extend(["-m", "dexjoco2_common.leaderboard.service"])
    return cmd, env


class PolicyClient:
    """One independent stream per slot. A timed out stream is never reused."""

    def __init__(self, command, rates, log, *, timeout=0, startup_timeout=600, heartbeat_timeout=300,
                 cancel, deform=None, mode="sync", pending_exits=None):
        self.timeout = timeout
        self.heartbeat_timeout = heartbeat_timeout
        self.prediction = None
        self.mode = mode
        self.paused = False
        self.rates = rates
        argv, env = command
        env = dict(env, DEXJOCO_HEARTBEAT_INTERVAL_S=str(min(30, heartbeat_timeout / 3)))
        self.isolation = "bubblewrap" if argv[0] == "bwrap" else "trusted-local"
        self.api_model = env.get("DEXJOCO_API_MODEL")
        self.pending_exits = pending_exits
        self.closed = False
        if pending_exits is not None:
            pending_exits.wait(cancel)
        with log.open("ab") as output:
            self.process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=output, env=env, start_new_session=True, bufsize=0)
        try:
            self.io = Frames(self.process.stdout.fileno(), self.process.stdin.fileno(), cancel=cancel)
            request = hello(rates, deform=deform, mode=mode)
            self.async_settings = request.get("async_settings")
            self.deform = request.get("deform_format")
            ready = self.exchange(request, timeout=startup_timeout)
            if (type(ready.get("feedback")) is not bool
                    or canonical(ready) != canonical(dict(request, type="ready", feedback=ready["feedback"]))):
                raise PolicyError("Invalid policy capabilities")
            self.feedback = ready["feedback"]
            if mode == ASYNC:
                self.pause(True)
        except BaseException:
            self.close()
            raise

    def send(self, header, buffers, timeout):
        self.io.within(timeout)
        self.io.send_bytes(canonical(header).encode())
        for buf in buffers:
            self.io.send_bytes(buf)

    def exchange(self, header, *, timeout=60):
        try:
            self.send(header, (), timeout)
            response = parse(self.io.recv_bytes(HEADER_LIMIT))
            if not isinstance(response, dict):
                raise PolicyError("Expected a JSON object")
            return response
        except (OSError, EOFError, ValueError, RecursionError) as exc:
            raise PolicyError(f"Policy {header['type']} failed: {exc}") from exc

    def start(self, case):
        if case["mode"] != self.mode:
            raise PolicyError("Policy and episode modes differ")
        self.reset = reset_message(case, uuid.uuid4().hex, self.rates, deform=self.deform)
        self.pending = {}
        self.count = self.total_ns = 0
        self.latency_ns = []
        self.pause(False)
        if self.exchange(self.reset) != dict(protocol=PROTOCOL, type="ready", session=self.reset["session"]):
            raise PolicyError("Policy did not acknowledge reset")
        if self.mode == ASYNC:
            self.pause(True)

    def pause(self, paused):
        if paused != self.paused:
            try:
                os.killpg(self.process.pid, signal.SIGSTOP if paused else signal.SIGCONT)
            except OSError as exc:
                raise PolicyError("Cannot control the policy process group") from exc
            self.paused = paused

    def _prediction(self, header, buffers):
        """Live traffic resets the silence timer but never the absolute deadline."""
        start = time.monotonic()
        deadline = start + (self.timeout or math.inf)
        silence = self.heartbeat_timeout or math.inf
        heartbeat = dict(protocol=PROTOCOL, type="heartbeat", session=self.reset["session"],
                         observation_step=header["step"])
        try:
            self.prediction = (start, None)
            self.send(header, buffers, min(silence, deadline - time.monotonic()))
            remaining = 4 * HEADER_LIMIT if self.mode == ASYNC else HEADER_LIMIT
            while True:
                self.io.within(min(silence, deadline - time.monotonic()))
                data = self.io.recv_bytes(min(HEADER_LIMIT, remaining))
                message = parse(data)
                if not isinstance(message, dict):
                    raise ValueError("Expected a policy response object")
                if message.get("type") == "heartbeat":
                    if canonical(message) != canonical(heartbeat):
                        raise ValueError("Unexpected heartbeat session or observation step")
                    self.prediction = (start, time.monotonic())
                    continue
                remaining -= len(data)
                yield message
        except TimeoutError as exc:
            if time.monotonic() >= deadline:
                raise PolicyError(f"Prediction exceeded --policy-timeout ({self.timeout:g}s)") from exc
            raise PolicyError(f"No policy response or heartbeat for {self.heartbeat_timeout:g}s") from exc
        except (OSError, EOFError, ValueError, RecursionError) as exc:
            raise PolicyError(f"Policy prediction failed: {exc}") from exc
        finally:
            self.prediction = None

    def responses(self, header, buffers):
        """Receive a complete Async response, possibly streamed in action parts."""
        step = header["step"]
        complete = dict(protocol=PROTOCOL, type="complete", session=self.reset["session"], observation_step=step)
        try:
            self.pause(False)
            for index, message in enumerate(self._prediction(header, buffers)):
                if index and canonical(message) == canonical(complete):
                    yield None, True
                    return
                if index == ASYNC_SETTINGS["max_parts"]:
                    raise ValueError("Too many action segments")
                part = message.get("type") == "action_part"
                if part:
                    message["type"] = "action"
                elif index:
                    raise ValueError("Expected action_part or complete")
                validate_action(self.reset, message, step)
                yield message, not part
                if not part:
                    return
        except (OSError, EOFError, ValueError, RecursionError) as exc:
            raise PolicyError(f"Invalid or incomplete Async response: {exc}") from exc

    def action(self, step, buffers):
        if self.feedback or step not in self.pending:
            header = observation_header(self.reset, step)
            validate_observation(self.reset, header, buffers)
            start = time.monotonic_ns()
            response = next(self._prediction(header, buffers))
            try:
                validate_action(self.reset, response, step)
            except ValueError as exc:
                raise PolicyError(str(exc)) from exc
            self.latency_ns.append(time.monotonic_ns() - start)
            self.total_ns += self.latency_ns[-1]
            self.count += 1
            revision = response["revision"]
            for target, action in enumerate(response["actions"], response["target_step"]):
                if target not in self.pending or revision > self.pending[target][0]:
                    self.pending[target] = revision, action
        if step not in self.pending:
            raise PolicyError("Sync response does not cover the current step")
        return self.pending.pop(step)[1]

    def end(self):
        self.pause(False)
        message = end_message(self.reset)
        if self.exchange(message) != message:
            raise PolicyError("Policy did not acknowledge end")
        if self.mode == ASYNC:
            self.pause(True)

    def abort(self):
        # Stop blocked frame transfers even if a descendant inherited the pipe.
        self.io.aborted = True
        try:
            os.killpg(self.process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.paused:
            try:
                self.pause(False)
            except PolicyError:
                pass
        self.process.stdin.close()
        self.process.stdout.close()
        reap(self.process, 1, label="policy", pending=self.pending_exits)
