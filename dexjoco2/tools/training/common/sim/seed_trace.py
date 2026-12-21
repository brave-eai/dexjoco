"""Per-attempt diagnostic journal, including the action preceding a simulator failure."""
import json
import os
import re
import shutil
import socket
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np


def plain(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(item) for item in value]
    if isinstance(value, np.ndarray):
        if value.dtype.kind != "f" or np.isfinite(value).all():
            return value.tolist()
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    return value


class SeedTrace:
    def __init__(self, path, seed, env, fixture, worker_log):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("x", encoding="utf-8")
        self.step = 0
        self.write("reset_requested", seed=seed, task=env.task_name, fixture=fixture,
                   host=socket.gethostname(), pid=os.getpid(), worker_log=worker_log,
                   tactile_method=env.tactile_method, action_frame=env.contract["action_frame"], state_layout=env.contract["state_layout"])

    def write(self, event, **data):
        row = dict(event=event, step=self.step, time_unix=time.time(), **data)
        self.stream.write(json.dumps(plain(row), separators=(",", ":"), allow_nan=False) + "\n")
        self.stream.flush()

    def observation(self, fields):
        # Exclude dense tactile images. Keep task-specific joint/contact fields,
        # object poses/velocities, robot joints, measured wrists and clocks.
        small = {k: v for k, v in fields.items() if np.size(v) <= 512}
        self.write("observation", fields=small)

    def close(self):
        self.stream.close()


class SimulatorFault(RuntimeError):
    """Only known recoverable simulator failures cross the retry boundary."""

    def __str__(self):
        # LocalVectorEnv transports only formatted tracebacks across processes.
        return "[DEXJOCO_SIM_FAULT] " + super().__str__()


def stage(name):
    print(f"ISAAC_STAGE {time.time():.6f} {os.getpid()} {name}", flush=True)


def memory_snapshot():
    fields = {}
    paths = {
        "/proc/meminfo": {"MemAvailable", "SwapFree", "Committed_AS", "CommitLimit"},
        "/proc/self/status": {"VmPeak", "VmSize", "VmRSS", "VmHWM", "Threads"},
    }
    for name, keys in paths.items():
        try:
            fields[name] = {k: v.strip() for line in Path(name).read_text().splitlines()
                            if (k := line.partition(":")[0]) in keys for v in [line.partition(":")[2]]}
        except OSError:
            pass
    for name in ("memory.current", "memory.max", "memory.events", "memory/memory.usage_in_bytes",
                 "memory/memory.limit_in_bytes", "memory/memory.failcnt", "memory/memory.oom_control"):
        try:
            fields[name] = (Path("/sys/fs/cgroup") / name).read_text().strip()
        except OSError:
            pass
    try:
        fields["shm_free_bytes"] = shutil.disk_usage("/dev/shm").free
    except OSError:
        pass
    return fields


def summarize_failure(destination, data):
    """Keep observed signatures separate from guesses about the underlying cause."""
    markers = [line.split(maxsplit=4) for line in data["stages"]]
    data["last_stage"] = markers[-1][3] if markers and len(markers[-1]) >= 4 else None
    if markers and len(markers[-1]) >= 2:
        try:
            data["seconds_since_stage_at_capture"] = round(data["captured_at"] - float(markers[-1][1]), 3)
        except ValueError:
            pass
    native = "\n".join(data.get("native_errors", []))
    data["omniclient_file_thread"] = "libomniclient.so" in native and "provider_file::FileThread" in native
    data["native_what"] = [line.strip() for line in native.splitlines() if "what():" in line]
    data["python_wait_for_viewport"] = False
    for path in destination.glob("*.py.txt"):
        try:
            stack = path.read_text(errors="replace").partition('"MainThread"')[2].split("\nThread ")[0]
            if "_wait_for_viewport" in stack:
                data["python_wait_for_viewport"] = True
            if stack:
                data["main_stack"] = [line.strip()[:360] for line in stack.splitlines() if line.strip()][:40]
        except OSError:
            pass
    for path in destination.glob("kit*.log"):
        try:
            with path.open("rb") as stream:
                stream.seek(max(0, path.stat().st_size - 512 * 1024))
                lines = stream.read().decode(errors="replace").splitlines()
            data["last_kit_events"] = [line[:512] for line in lines if
                                       "Waiting for viewport" in line or "Opening filesystem asset" in line
                                       or ("[Error]" in line and "crashreporter" not in line)][-12:]
        except OSError:
            pass


def archive_failure(log, context, exc, process=None):
    """Collect accessible diagnostics from the shared IPC directory."""
    destination = log.parent / "worker_failures" / log.stem
    destination.mkdir(mode=0o700, parents=True, exist_ok=True)
    data = dict(context, captured_at=time.time(), worker_log=str(log),
                exception="".join(traceback.format_exception(exc)),
                launcher_pid=process.pid if process else None,
                launcher_returncode=process.poll() if process else None)
    data["parent_memory_at_capture"] = memory_snapshot()
    copied = []
    missing = []
    stages = []
    if log.exists():
        shutil.copy2(log, destination / "worker.log")
        # Previous-crash upload messages often name another worker's dump.
        content = log.read_text(errors="replace")
        sources = set()
        data["native_errors"] = [line for line in content.splitlines() if
                                 ("LLVM ERROR:" in line or "terminate called" in line or "what():" in line or
                                  ("[Fatal]" in line and "[previous crash]" not in line))]

        for line in content.splitlines():
            if line.startswith("ISAAC_STAGE "):
                stages.append(line)
            if "[crash] Wrote dump file" in line:
                match = re.search(r"Wrote dump file '([^']+\.dmp)'", line)
                if match:
                    dump = Path(match[1])
                    sources.update([dump, dump.with_suffix(".dmp.toml"), dump.with_suffix(".py.txt")])
            if "Logging to file:" in line:
                match = re.search(r"Logging to file: (.+?\.log)(?:\s|$)", line)
                if match:
                    sources.add(Path(match[1]))
        for source in sorted(sources):
            try:
                shutil.copy2(source, destination / source.name)
                copied.append(str(source))
            except OSError as error:
                missing.append(dict(path=str(source), error=str(error)))
    data.update(stages=stages, copied=copied, unavailable=missing)
    summarize_failure(destination, data)
    plan_file = log.parent / "recording.json"
    if plan_file.is_file():
        try:
            plan = json.loads(plan_file.read_text())
            data["recording_directory_at_failure"] = plan["directory"]
        except (OSError, ValueError, KeyError, TypeError) as error:
            data["recording_plan_error"] = str(error)
        else:
            if context.get("seed") is not None and plan.get("trace_root"):
                traces = Path(plan["trace_root"]) / context["task"] / f"seed-{context['seed']}"
                data["attempt_traces"] = [str(path.relative_to(plan["trace_root"]))
                                          for path in traces.glob(log.stem + "-*.jsonl")]
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,driver_version,memory.used,memory.total",
                              "--format=csv"], capture_output=True, text=True, timeout=4)
        data["gpu_at_capture"] = (gpu.stdout or gpu.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as error:
        data["gpu_snapshot_error"] = str(error)
    tmp = destination / "failure.tmp"
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(destination / "failure.json")
    return destination
