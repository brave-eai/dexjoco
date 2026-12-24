"""Official EnvHub provider: a threaded vector of independent Isaac subprocesses."""

import fcntl
import json
import math
import os
import select
import subprocess
import time
import traceback
import uuid
from concurrent.futures import CancelledError, ThreadPoolExecutor, wait
from functools import partial
from io import BytesIO
from multiprocessing.connection import Listener, answer_challenge, deliver_challenge
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.vector.utils import batch_space, concatenate, create_empty_array

from dexjoco2_common.leaderboard.transport import Frames, reap
from tools.training.common.policy_contract import HAND_FIRST, MIDPOINT_FRAME, tactile_features
from tools.training.common.sim.seed_trace import SimulatorFault, archive_failure


def sim_settings(task, *, contract, **kwargs):
    """Describe the action layout selected by the very same policy converter."""
    if contract["state_layout"] == HAND_FIRST and contract["action_frame"] == MIDPOINT_FRAME:
        layout = "dual-base-midpoint-flu-hand-rad-xyz-m-matrix-columns6d"
    elif contract["state_layout"] in ("per_side", "wrists_then_hands") and contract["action_frame"] == "absolute_world":
        layout = "absolute-world-xyz-m-matrix-columns6d-hand-rad"
    else:
        raise ValueError("Inconsistent action frame and feature layout")
    return dict(fps=contract["fps"], control_mode="eef_pose", semantics="dexjoco2-" + layout,
                robot_type="panda_sharpa")


def parse_sim_devices(value):
    devices = [device.strip() for device in value.split(",")]
    if any(not device.startswith("cuda:") or not device[5:].isdigit() for device in devices):
        raise ValueError("Expected a comma-separated list of simulator GPUs such as cuda:1,cuda:2,cuda:3")
    return devices


class IsaacProcessEnv(gym.Env):
    """Expose one independent simulation interpreter as a Gymnasium environment."""

    render_mode = "rgb_array"
    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        *,
        worker_command,
        ipc_dir,
        contract,
        reset_episode,
        initialization,
        max_steps,
        device,
        cpu_ids,
        kit_args,
        timeout=600,
        tactile_modalities=(),
        planned_seed=None, slot=None, startup_attempt=1,
        worker_module="tools.training.common.sim.sim_worker",
        cancel=None,
        trace_root=None,
        socket_dir=None,
        on_worker_log=None,
        pending_exits=None,
    ):
        """Initialize the view or worker resources, releasing partial resources on failure."""
        self._worker = self._connection = self.descriptor = None
        self._closed = False
        self._pending_exits = pending_exits
        if pending_exits is not None:
            pending_exits.wait(cancel)
        self._ego = None
        self.timeout = timeout
        self._trace_root = trace_root
        directory = Path(ipc_dir)
        directory.mkdir(parents=True, exist_ok=True)
        self.recording_plan = directory / "recording.json"
        self.task_name = contract["task"]
        token = uuid.uuid4().hex
        socket_path = str(Path(socket_dir or directory) / (token + ".sock"))
        if len(os.fsencode(socket_path)) >= 104:
            raise ValueError("Unix socket path too long; select a shorter shared --ipc-dir")
        auth = os.urandom(32)
        log = directory / (token + ".log")
        self.log_path = log
        self._on_worker_log = on_worker_log
        self._failure_saved = False
        self._context = dict(task=self.task_name, device=device, worker_command=worker_command,
                             reset_episode=str(reset_episode), initialization=initialization, cpus=list(cpu_ids or []),
                             kit_args=kit_args, slot=slot, planned_seed=planned_seed, startup_attempt=startup_attempt,
                             timeout=timeout, phase="startup", seed=None, step=0, started_at=time.time())
        try:
            with Listener(socket_path, family="AF_UNIX") as listener:
                with log.open("wb") as output:
                    self._worker = subprocess.Popen(
                        [
                            *worker_command,
                            "-u",
                            "-m",
                            worker_module,
                            "--socket",
                            socket_path,
                            "--auth",
                            auth.hex(),
                        ],
                        stdout=output,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                if on_worker_log is None:
                    print(f"ISAAC_WORKER pid={self._worker.pid} device={device} log={log}", flush=True)
                else:
                    on_worker_log(log)
                deadline = time.monotonic() + timeout
                while not select.select([listener._listener._socket], [], [], min(0.1, timeout))[0]:
                    if cancel is not None and cancel.is_set():
                        raise CancelledError()
                    if self._worker.poll() is not None:
                        # A bad command, missing module or failed docker exec is not a physics fault.
                        code = self._worker.returncode
                        if 0 <= code < 128:
                            raise RuntimeError(f"Isaac launcher exited with code {code}, see {log}")
                        raise SimulatorFault(f"Worker exited with code {self._worker.returncode}; see {log}")
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Worker did not connect; see {log}")
                self._connection = listener.accept()
                self._frames = Frames(self._connection.fileno(), cancel=cancel)
                # Bound both halves of mutual authentication with one deadline.
                self._frames.within(min(timeout, 10))
                deliver_challenge(self._frames, auth)
                answer_challenge(self._frames, auth)
            self._send(
                {
                    "contract": contract,
                    "reset_episode": reset_episode,
                    "initialization": initialization,
                    "tactile_modalities": list(tactile_modalities),
                    "max_steps": max_steps,
                    "device": device,
                    "cpu_ids": cpu_ids,
                    "kit_args": kit_args,
                }
            )
            desc = self._receive()
            self.metadata = {"render_modes": ["rgb_array"], "render_fps": desc["fps"]}
            self.task_description = desc["task_description"]
            self._max_episode_steps = int(desc["episode_steps"])
            self.action_space = spaces.Box(-np.inf, np.inf, (desc["action_dim"],), np.float32)
            pixels = {
                k.split("/", 1)[1]: spaces.Box(0, 255, tuple(s), np.dtype(d))
                for k, (s, d) in desc["observation"].items()
                if k.startswith("pixels/")
            }
            self.observation_space = spaces.Dict(
                {
                    "agent_pos": spaces.Box(-np.inf, np.inf, (contract["dim"],), np.float32),
                    "pixels": spaces.Dict(pixels),
                    **{k: spaces.Box(0 if k.startswith("tactile.") else -np.inf, np.inf, tuple(s), np.dtype(d))
                       for k, (s, d) in desc["observation"].items()
                       if k.startswith(("tactile.", "finger_wrench."))},
                }
            )
            self.descriptor = desc
        except BaseException as exc:
            try:
                self.close()
            finally:
                self._save_failure(exc)
            if isinstance(exc, (EOFError, ConnectionError, TimeoutError)):
                raise SimulatorFault(f"Startup IPC failed, see {log}") from exc
            raise

    def _save_failure(self, exc):
        if self._failure_saved:
            return
        try:
            path = archive_failure(self.log_path, self._context, exc, self._worker)
            self._failure_saved = True
            if self._on_worker_log is None:
                print(f"ISAAC_FAILURE {path}", flush=True)
            else:
                self._on_worker_log(path / "failure.json")
        except Exception as diagnostic_error:
            print(f"ISAAC_FAILURE archive error: {diagnostic_error}; log={self.log_path}", flush=True)

    def _send(self, data):
        self._frames.within(self.timeout).send_bytes(json.dumps(data, allow_nan=False).encode())

    def _recv_bytes(self, limit, timeout):
        return self._frames.within(timeout).recv_bytes(limit)

    def _observe(self):
        with np.load(BytesIO(self._recv_bytes(64 * 1024**2, min(30, self.timeout))), allow_pickle=False) as arrays:
            pixels = {key.split("/", 1)[1]: arrays[key] for key in arrays.files if key.startswith("pixels/")}
            observation = {key: arrays[key] for key in arrays.files if not key.startswith("pixels/")}
        self._ego = pixels["ego"]
        return dict(observation, pixels=pixels)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options:
            raise ValueError("Use reset_episode to choose the initial scene")
        destination = max_steps = plan = None
        if self.recording_plan.exists():
            plan = json.loads(self.recording_plan.read_text())
            max_steps = plan["max_steps"]
            if (self.task_name in plan["tasks"] and seed is not None
                    and plan["first_seed"] <= seed < plan["first_seed"] + plan["count"]):
                destination = str(Path(plan["directory"]) / self.task_name)
        trace_path = None
        trace_root = self._trace_root or os.getenv("DEXJOCO_EVAL_TRACE_DIR")
        if plan and plan["trace_root"] and self.task_name in plan["tasks"]:
            trace_root = plan["trace_root"]
        if trace_root:
            attempt = f"{self.log_path.stem}-{uuid.uuid4().hex[:8]}.jsonl"
            trace_path = str(Path(trace_root).resolve() / self.task_name / f"seed-{seed}" / attempt)
        self._context.update(phase="reset", seed=seed, step=0, trace_path=trace_path)
        try:
            return self._reset_worker(seed, destination, max_steps, trace_path)
        except Exception as exc:
            self._save_failure(exc)
            if isinstance(exc, (EOFError, ConnectionError, TimeoutError)):
                raise SimulatorFault(f"Worker IPC failed, see {self.log_path}") from exc
            raise

    def _reset_worker(self, seed, destination, max_steps, trace_path):
        self._send({"command": "reset", "seed": seed, "destination": destination, "max_steps": max_steps,
                    "trace_path": trace_path, "worker_log": str(self.log_path)})
        result = self._receive()
        return self._observe(), result

    def render(self):
        if self._ego is None:
            raise RuntimeError("Reset before rendering")
        return self._ego.copy()

    def _receive(self):
        result = json.loads(self._recv_bytes(1024 * 1024, self.timeout))
        if "error" in result:
            if result.get("simulator_fault"):
                raise SimulatorFault(result["error"])
            raise RuntimeError(result["error"])
        return result

    def close(self):
        """Close only this connection and child process, including partial startup."""
        if self._closed:
            return
        self._closed = True
        grace = 0
        if self._connection is not None:
            # Never send a close command into an incomplete handshake or a failed frame.
            if self.descriptor is not None and not self._failure_saved and self._worker.poll() is None:
                try:
                    self._frames.within(0.2).send_bytes(b'{"command":"close"}')
                    grace = 6
                except (OSError, CancelledError):
                    pass
            self._connection.close()
        if self._worker is not None:
            reap(self._worker, grace, label=f"simulator {self._context['device']}", pending=self._pending_exits)

    def step(self, action):
        """Advance unfinished environments once and retain their terminal metrics."""
        self._context.update(phase="step", step=self._context["step"] + 1)
        try:
            return self._step_worker(action)
        except Exception as exc:
            self._save_failure(exc)
            if isinstance(exc, (EOFError, ConnectionError, TimeoutError)):
                raise SimulatorFault(f"Worker IPC failed, see {self.log_path}") from exc
            raise

    def _step_worker(self, action):
        self._send({"command": "step", "action": np.asarray(action).tolist()})
        result = self._receive()
        info = {
            "is_success": result["success"],
            "metrics": {
                k: result[k]
                for k in (
                    "executed_physics_steps",
                    "task_terminated",
                    "runner_step_limit_reached",
                )
            },
        }
        return (
            self._observe(),
            result["reward"],
            result["terminated"],
            result["truncated"],
            info,
        )


def _start_isaac_process(**options):
    try:
        return _open_isaac_process(**options, startup_attempt=1)
    except SimulatorFault:
        print(f"Retrying Isaac startup for slot {options['slot']}, seed {options['planned_seed']}", flush=True)
        return _open_isaac_process(**options, startup_attempt=2)


def _open_isaac_process(**options):
    startup_lock = os.getenv("DEXJOCO_ISAAC_STARTUP_LOCK")
    if not startup_lock:
        return IsaacProcessEnv(**options)
    # Serialize Kit startup across evaluation jobs. Once initialized, the
    # vector's workers still reset and step concurrently.
    with open(startup_lock, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return IsaacProcessEnv(**options)


class IsaacVectorEnv(gym.vector.VectorEnv):
    """Run independent Isaac processes concurrently and freeze each finished slot until reset."""

    def __init__(self, n_envs, options, *, defer_start=False):
        if n_envs < 1:
            raise ValueError("At least one Isaac environment is required")
        self.num_envs = n_envs
        self.closed = False
        self._last = []
        self.envs = [None] * n_envs
        self._pool = ThreadPoolExecutor(max_workers=n_envs)
        self._plan = Path(options["ipc_dir"]) / "recording.json"
        self._failures = {}
        options = dict(options)
        devices = options.pop("devices")
        if not devices:
            raise ValueError("Explicit simulation devices are required")
        commands = options.pop("worker_commands", None)
        if commands is None:
            commands = [options.pop("worker_command")]
        if len(commands) not in (1, len(devices), n_envs):
            raise ValueError("Specify one Isaac command, one per simulator GPU, or one per environment")
        cores = sorted(os.sched_getaffinity(0))
        # Keep device, container and CPU affinity stable across replacements.
        self._slots = [
            dict(options, slot=i, device=devices[i % len(devices)], worker_command=commands[i % len(commands)],
                 cpu_ids=cores[i::n_envs][:12] or [cores[i % len(cores)]])
            for i in range(n_envs)
        ]
        if defer_start:
            self._describe_fixture(options)
        else:
            # A served task may have its fixture mounted only in Docker.
            try:
                self._run(self._start, range(n_envs))
                first = self.envs[0]
                self.single_action_space = first.action_space
                self.single_observation_space = first.observation_space
                self.metadata = dict(first.metadata, autoreset_mode=gym.vector.AutoresetMode.DISABLED)
                self.task_description = first.task_description
                self._max_episode_steps = first._max_episode_steps
            except BaseException:
                self.close()
                raise
        self.action_space = batch_space(self.single_action_space, n_envs)
        self.observation_space = batch_space(self.single_observation_space, n_envs)

    def _describe_fixture(self, options):
        """Provide the LeRobot descriptor before starting Kit or allocating worker resources."""
        contract = options["contract"]
        fixture = Path(options["reset_episode"])
        if fixture.suffix == ".zarr":
            fixture = fixture.parent
        metadata = json.loads((fixture / "metadata.json").read_text())
        fps = float(metadata["data_fps"])
        self._max_episode_steps = math.ceil(float(metadata.get("time_limit") or 60) * fps)
        if options.get("max_steps") is not None:
            self._max_episode_steps = min(self._max_episode_steps, options["max_steps"])
        self.task_description = contract["instruction"]
        self.metadata = dict(render_modes=["rgb_array"], render_fps=fps,
                             autoreset_mode=gym.vector.AutoresetMode.DISABLED)
        self.single_action_space = spaces.Box(-np.inf, np.inf, (contract["dim"],), np.float32)
        pixels = {name: spaces.Box(0, 255, (height, width, channels), np.uint8)
                  for name, (channels, height, width) in contract["image_shapes"].items()}
        fields = dict(agent_pos=spaces.Box(-np.inf, np.inf, (contract["dim"],), np.float32),
                      pixels=spaces.Dict(pixels))
        sensors = tactile_features(contract["sides"], options.get("tactile_modalities", ()))
        for key, shape in sensors.items():
            low = 0 if key.startswith("observation.tactile.") else -np.inf
            fields[key.removeprefix("observation.")] = spaces.Box(low, np.inf, shape, np.float32)
        self.single_observation_space = spaces.Dict(fields)

    def _start(self, i, seed=None):
        # Only preflight has its own retry. Evaluation retries are counted per seed.
        if seed is None:
            worker = _start_isaac_process(**self._slots[i], planned_seed=None)
        else:
            worker = _open_isaac_process(**self._slots[i], planned_seed=seed,
                                         startup_attempt=self._failures.get(seed, 0) + 1)
        self.envs[i] = worker
        if hasattr(self, "single_action_space") and (
            worker.action_space != self.single_action_space
            or worker.observation_space != self.single_observation_space
            or worker._max_episode_steps != self._max_episode_steps
            or not np.isclose(worker.metadata["render_fps"], self.metadata["render_fps"])
            or worker.task_description != self.task_description
        ):
            raise ValueError("Isaac worker description differs from evaluation contract or fixture")

    def _run(self, fn, active, actions=None):
        # Drain siblings even on an unexpected error before tearing down their sockets.
        jobs = {i: self._pool.submit(fn, i, actions[i] if actions is not None else None) for i in active}
        wait(jobs.values())
        for i, job in jobs.items():
            result = job.result()
            if result is not None:
                self._last[i] = result

    def _advance(self, i, action=None):
        try:
            if action is not None:
                return self.envs[i].step(action)
            if self.envs[i] is None:
                self._start(i, self._seeds[i])
            obs, _ = self.envs[i].reset(seed=self._seeds[i])
            return obs, 0., False, False, {}
        except SimulatorFault as exc:
            if not self._recover:
                raise
            worker, self.envs[i] = self.envs[i], None
            if worker is not None:
                worker.close()
            seed = self._seeds[i]
            print(f"ISAAC_FAULT slot={i} seed={seed} {exc}", flush=True)
            try:
                self._failures[seed] = self._failures.get(seed, 0) + 1
                error = dict(seeds=[seed], slot=i, device=self._slots[i]["device"],
                             attempt=self._failures[seed], traceback=traceback.format_exc())
                with self._errors.open("a") as out:
                    out.write(json.dumps(error) + "\n")
            except OSError as error:
                print(f"ISAAC_FAULT logging failed: {error}", flush=True)
            return self._inactive(failed=True)

    def _inactive(self, failed=False):
        # LeRobot requires fixed-size batches even when only a subset runs.
        obs = create_empty_array(self.single_observation_space, fn=lambda shape, dtype: np.zeros(shape[1:], dtype))
        return obs, 0., False, True, dict(is_success=False, metrics=dict(
            executed_physics_steps=0, task_terminated=False, runner_step_limit_reached=False, simulator_error=failed))

    def _observations(self):
        """Execute observations."""
        rows = [result[0] for result in self._last]
        space = self.single_observation_space
        return concatenate(space, rows, create_empty_array(space, n=self.num_envs))

    def reset(self, *, seed=None, options=None):
        """Reset all selected environments or reconstruct this scene before a new episode."""
        if isinstance(seed, int):
            seed = list(range(seed, seed + self.num_envs))
        if self.closed:
            raise RuntimeError("Cannot reset a closed Isaac vector")
        if options:
            raise ValueError("Use reset_episode to choose the initial scene")
        seeds = [None] * self.num_envs if seed is None else list(seed)
        if len(seeds) != self.num_envs:
            raise ValueError("Expected one seed per Isaac slot")
        self._seeds = seeds
        self._recover = self._plan.is_file()
        if self._recover:
            directory = Path(json.loads(self._plan.read_text())["directory"])
            self._errors = directory / "seed_results" / self._slots[0]["contract"]["task"] / "errors.jsonl"
        # The evaluation driver passes None for idle slots only during a masked rollout.
        active = [i for i, value in enumerate(seeds) if not self._recover or value is not None]
        if not active:
            active = range(self.num_envs)
        self._last = [None] * self.num_envs
        self._run(self._advance, active)
        self._last = [row or self._inactive() for row in self._last]
        return self._observations(), {}

    def step(self, actions):
        """Only active slots receive policy actions, including after a sibling fault."""
        if self.closed or not self._last:
            raise RuntimeError("Reset an open Isaac vector before stepping")
        if len(actions) != self.num_envs:
            raise ValueError("Expected one action per Isaac slot")
        active = []
        for i, (obs, _, term, trunc, info) in enumerate(self._last):
            if term or trunc:
                self._last[i] = (obs, 0., term, trunc, info)
            else:
                active.append(i)
        self._run(self._advance, active, actions)
        _, rewards, terminated, truncated, infos = zip(*self._last, strict=True)
        info = {
            "is_success": np.array([row["is_success"] for row in infos]),
            "metrics": {
                k: np.array([row["metrics"][k] for row in infos])
                for k in (
                    "executed_physics_steps",
                    "task_terminated",
                    "runner_step_limit_reached",
                )
            },
        }
        if self._recover:
            info["metrics"]["simulator_error"] = np.array([row["metrics"].get("simulator_error", False) for row in infos])
        return (
            self._observations(),
            np.array(rewards),
            np.array(terminated),
            np.array(truncated),
            info,
        )

    def close(self, **kwargs):
        """Release only the worker processes and resources owned by this instance."""
        if not self.closed:
            self.closed = True
            # LeRobot allows 10 seconds for the vector process to exit. Close slots concurrently.
            with self._pool:
                list(self._pool.map(self._close_slot, range(self.num_envs)))
            self.envs.clear()
            self._last.clear()

    def _close_slot(self, i):
        if self.envs[i] is not None:
            self.envs[i].close()


def vector_env_fns(task, n_envs, **options):
    """Return lazy factories for an independent vector of simulator workers."""
    name = options["contract"]["task"]
    if task not in ("", name) or n_envs < 1:
        raise ValueError("Invalid requested task or environment count")
    return {name: {0: partial(IsaacVectorEnv, n_envs, options)}}
