"""Evaluator end of the Sync policy protocol. No submitted code is imported here."""

import os
from pathlib import Path
import subprocess
import time
import uuid

from dexjoco2_common import leaderboard
from dexjoco2_common.leaderboard.bundle import PROTOCOL, canonical, parse
from dexjoco2_common.leaderboard.protocol import (
    end_message, observation_header, reset_message, validate_action, validate_observation,
)
from dexjoco2_common.leaderboard.service import HEADER_LIMIT, hello
from dexjoco2_common.leaderboard.transport import Frames, reap


class PolicyError(RuntimeError):
    pass


def launch_command(python, script, checkpoint, *, trusted_local):
    """Return an argv and a fresh environment. No policy access to the worker IPC mount."""
    root = Path(__file__).resolve().parents[2]
    python = Path(python).absolute()
    env = dict(PATH="/usr/bin:/bin", USER="policy", PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
               HF_HUB_OFFLINE="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    if script and checkpoint:
        raise ValueError("Select one policy backend")
    if trusted_local:
        env.update(PYTHONPATH=f"{root}/tools:{root}", HOME=os.environ.get("HOME", "/tmp"))
        cmd = [str(python)]
    else:
        env.update(HOME="/tmp", PYTHONPATH="/app:/app/tools")
        cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--cap-drop", "ALL",
               "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib",
               "--symlink", "usr/lib64", "/lib64", "--symlink", "usr/bin", "/bin",
               "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--chdir", "/tmp"]
        # The Python prefix is an evaluator-selected runtime, never a submitted environment.
        prefix = python.parent.parent
        if prefix != Path("/usr"):
            if python.parent.name != "bin" or not (prefix / "lib").is_dir() or prefix == Path("/"):
                raise ValueError("Use a standalone Python prefix or /usr/bin/python3")
            cmd.extend(["--ro-bind", str(prefix), "/runtime"])
            python = Path("/runtime/bin") / python.name
        src = Path(leaderboard.__file__).parent
        for path in ("__init__.py", "bundle.py", "protocol.py", "service.py", "transport.py", "resources/rules.json"):
            cmd.extend(["--ro-bind", str(src / path), f"/app/tools/dexjoco2_common/leaderboard/{path}"])
        if script:
            cmd.extend(["--ro-bind", str(script), "/app/policy.py"])
            script = "/app/policy.py"
        if checkpoint:
            cmd.extend(["--ro-bind", str(checkpoint), "/model",
                        "--ro-bind", str(root / "tools/training"), "/app/tools/training",
                        "--ro-bind", str(root / "tools/leaderboard/lerobot.py"), "/app/adapter.py",
                        "--ro-bind", str(src.parent / "tacmap_image.py"), "/app/tools/dexjoco2_common/tacmap_image.py"])
            checkpoint = "/model"
        cmd.append(str(python))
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

    def __init__(self, command, rates, log, *, timeout, cancel, deform=None):
        self.timeout = timeout
        self.rates = rates
        argv, env = command
        with log.open("ab") as output:
            self.process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=output, env=env, start_new_session=True, bufsize=0)
        try:
            self.io = Frames(self.process.stdout.fileno(), self.process.stdin.fileno(), cancel=cancel)
            request = hello(rates, deform=deform)
            self.deform = request.get("deform_format")
            ready = self.exchange(request)
            if (type(ready.get("feedback")) is not bool
                    or canonical(ready) != canonical(dict(request, type="ready", feedback=ready["feedback"]))):
                raise PolicyError("Invalid policy capabilities")
            self.feedback = ready["feedback"]
        except BaseException:
            self.close()
            raise

    def exchange(self, header, buffers=()):
        try:
            self.io.within(self.timeout)
            self.io.send_bytes(canonical(header).encode())
            for buf in buffers:
                self.io.send_bytes(buf)
            response = parse(self.io.within(self.timeout).recv_bytes(HEADER_LIMIT))
            if not isinstance(response, dict):
                raise PolicyError("Expected a JSON object")
            return response
        except (OSError, EOFError, ValueError, RecursionError) as exc:
            raise PolicyError(f"Policy {header['type']} failed: {exc}") from exc

    def start(self, case):
        self.reset = reset_message(case, uuid.uuid4().hex, self.rates, deform=self.deform)
        self.pending = {}
        self.count = self.total_ns = 0
        if self.exchange(self.reset) != dict(protocol=PROTOCOL, type="ready", session=self.reset["session"]):
            raise PolicyError("Policy did not acknowledge reset")

    def action(self, step, buffers):
        if self.feedback or step not in self.pending:
            header = observation_header(self.reset, step)
            validate_observation(self.reset, header, buffers)
            start = time.monotonic_ns()
            response = self.exchange(header, buffers)
            try:
                validate_action(self.reset, response, step)
            except ValueError as exc:
                raise PolicyError(str(exc)) from exc
            self.total_ns += time.monotonic_ns() - start
            self.count += 1
            revision = response["revision"]
            for target, action in enumerate(response["actions"], response["target_step"]):
                if target not in self.pending or revision > self.pending[target][0]:
                    self.pending[target] = revision, action
        if step not in self.pending:
            raise PolicyError("Sync response does not cover the current step")
        return self.pending.pop(step)[1]

    def end(self):
        message = end_message(self.reset)
        if self.exchange(message) != message:
            raise PolicyError("Policy did not acknowledge end")

    def close(self):
        self.process.stdin.close()
        self.process.stdout.close()
        reap(self.process, 1)
