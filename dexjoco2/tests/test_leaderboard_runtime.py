"""Sync and Async evaluation, sensor delivery and recovery with a shared simulator stub."""

from concurrent.futures import CancelledError
from contextlib import closing
from functools import partial
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
from textwrap import indent
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from dexjoco2_common.leaderboard.bundle import PROTOCOL, RULES, digest
from dexjoco2_common.leaderboard.manifest import Suite, manifest
from dexjoco2_common.leaderboard.protocol import (
    ASYNC, ASYNC_SETTINGS, observation_header, reset_message, validate_observation, validate_payload,
)
from dexjoco2_common.leaderboard.scoring import validate_result, validate_run
from dexjoco2_common.leaderboard.timeline import Timeline, replay
from dexjoco2_common.leaderboard.timing import timing_report
from dexjoco2_common.leaderboard.transport import PendingExits, ShutdownTimeout, reap
from dexjoco2_common.tacmap_image import TACMAP_ENCODING, tacmap_image
from tools.leaderboard.async_loop import AsyncLoop, blend_actions
from tools.leaderboard.evaluator import Slot, evaluate, pin, publish, result
from tools.leaderboard.progress import Progress, lines
from tools.leaderboard.reporting import report
from tools.leaderboard.__main__ import select_cases
from tools.leaderboard.tactile import TactileWindow
from tools.leaderboard.replay_wrench import compare
from tools.leaderboard.policy import PolicyClient, PolicyError, launch_command
from tools.leaderboard.simulation import LeaderboardEnv, contract_for, fault_reason, public_buffers, validate_worker
from tools.leaderboard.worker import worker_cache
from tools.training.common.sim.dexjoco_env import UnifiedEnv
from tools.training.common.sim.envhub import sim_settings
from tools.training.common.sim.seed_trace import SimulatorFault
from tools.training.common.lerobot_compat import validate_reset_options

USB = "insert_usb"
CABINET = "cabinet_retrieval"
CASES = [row for row in manifest("sync", tasks=[USB, CABINET]) if row["condition"] == "standard"]
RUN = dict(protocol=PROTOCOL, suite="public", mode="sync", suite_sha256=CASES[0]["suite_sha256"],
           system_id="test", delivered_hz={}, evaluation="diagnostic", isolation="trusted-local")
FULL_RUN = dict(RUN, evaluation="full", model_name="test", model_version="1", method_type="il",
                policy_scope="single_frozen", external_data=[], used_hz={})
ASYNC_RUN = dict(RUN, mode=ASYNC, async_settings=ASYNC_SETTINGS)
ASYNC_CASE = next(manifest(ASYNC, tasks=[USB]))
MS = 1_000_000


def run_episodes(cases, run, output, *args, **kwargs):
    data = evaluate(cases, run, output, *args, **kwargs)
    assert json.loads((output / "report.json").read_text()) == data
    return [json.loads(line) for line in (output / "results.jsonl").read_text().splitlines()]


def state(n):
    return np.tile(np.array([0.] * 25 + [1., 0., 0., 0., 1., 0.], np.float32), n)


def observation(case):
    return dict(agent_pos=state(1 if case["task"] == USB else 2), object_pose="private",
                pixels={k: np.zeros((480, 640, 3), np.uint8) for k in ("ego", "wrist_left", "wrist_right")})


def descriptor(case):
    c = contract_for(case["task"])
    actual = dict(suite_sha256=case["suite_sha256"], fixture_sha256=case["fixture_sha256"],
                  initialization="task-default", signature=c["signature"], physics_hz=120, tactile_hz={},
                  cameras=c["cameras"], sides=c["sides"], tactile_method=RULES["tactile_method"],
                  visual_seed=case["visual_seed"])
    return dict(effective=actual, fps=30, action_dim=c["dim"], task_description=c["instruction"],
                episode_steps=case["limit_ticks"] // 4)


class Worker:
    def __init__(self, case, history, failures, *, finish=2):
        self.descriptor = descriptor(case)
        self.case = case
        self.history = history
        self.failures = failures
        self.finish = finish
        self.closed = False

    def reset(self, *, seed):
        self.seed = seed
        self.actions = []
        self.history.setdefault(seed, []).append(self.actions)
        return observation(self.case), dict(seed=seed, steps=self.descriptor["episode_steps"],
                                            recipe_sha256=digest(seed), judgement_sha256=digest(self.case["task"]))

    def step(self, action):
        assert not self.closed
        self.actions.append(None if action is None else action[0])
        if self.failures.get(self.seed, 0):
            self.failures[self.seed] -= 1
            raise SimulatorFault("test fault")
        done = len(self.actions) == self.finish
        info = dict(is_success=done, metrics=dict(executed_physics_steps=1 if done else 4))
        return observation(self.case), 0, done, False, info

    def close(self):
        self.closed = True


def policy_factory(folder, cancel=None, script=None, *, isolated=False, rates=None, timeout=5, **settings):
    cmd = launch_command(sys.executable, script, None, trusted_local=not isolated)
    return partial(PolicyClient, cmd, rates or {}, folder / "policy.log", timeout=timeout, cancel=cancel, **settings)


def scripted_policy(folder, body, *, mode=ASYNC, **options):
    """Run a small test action handler in the real policy subprocess."""
    script = folder / "policy.py"
    script.write_text(f"""import time
from dexjoco2_common.leaderboard.service import Hold, serve
class TestPolicy(Hold):
    def configure(self, hello):
        assert hello["mode"] == {mode!r}
        self.hello = hello
    def reset(self, message):
        self.episode = message
        super().reset(message)
    def act(self, header, buffers):
        act = super().act(header, buffers)
{indent(body, "        ")}
serve(TestPolicy)
""")
    return policy_factory(folder, script=script, mode=mode, **options)


def test_cache_lease_survives_contention_and_releases_on_crash(tmp_path, monkeypatch):
    root = tmp_path / "cache root"
    monkeypatch.setenv("XDG_CACHE_HOME", str(root))
    monkeypatch.setenv("DEXJOCO2_KIT_ARGS", "--portable-root /shared --extra")
    script = """import json, os, sys, time
from tools.leaderboard import worker
def simulate(*, episode_reader, describe):
    episode_reader(None, None)
    print(json.dumps([sys.argv[1:], os.environ["DEXJOCO2_KIT_ARGS"], os.environ["WARP_CACHE_PATH"],
                      os.environ["CUDA_CACHE_PATH"], os.environ["XDG_CACHE_HOME"]]), flush=True)
    time.sleep(60)
worker.sim_worker.main = simulate
worker.Fixture = lambda *args: None
worker.wait_for_renderer = lambda: None
worker.main()
"""
    first = root / "dexjoco2" / "leaderboard" / "slot-0"
    with subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True) as process:
        try:
            assert process.stdout.readline().strip() == f"ISAAC_CACHE {first}"
            args, extra, *paths = json.loads(process.stdout.readline())
            assert args == ["--portable-root", str(first / "kit")] and extra.strip() == "--extra"
            assert paths == [str(first / k) for k in ("warp", "cuda", "xdg")]
            (first / "kit" / "warm").touch()
            with worker_cache() as second:
                assert second == first.with_name("slot-1")
        finally:
            process.kill()
    with worker_cache() as reused:
        assert reused == first and (reused / "kit" / "warm").exists()


def test_simulator_failure_evidence(tmp_path):
    log = tmp_path / "worker.log"
    log.write_text("[Info] Cache base layer is locked, forking /cache/1\n[previous crash] [Fatal] core dumped")
    assert fault_reason(EOFError(), "step", None, log) == "unknown"
    assert fault_reason(EOFError(), "step", -11, log) == "worker_crash"
    assert fault_reason(SimulatorFault("Invalid task physics"), "step", None, log) == "physics_error"
    log.write_text("[Error] Failed to acquire shader cache lock")
    assert fault_reason(EOFError(), "startup", 1, log) == "cache_conflict"
    log.write_text("[Info] Cache base layer is locked, forking /cache/1\n[Error] ERROR_OUT_OF_DEVICE_MEMORY")
    assert fault_reason(TimeoutError(), "startup", -15, log) == "gpu_oom"


def test_stalled_worker_handshake_is_reaped(tmp_path):
    client = """import os, socket, sys, time
conn = socket.socket(socket.AF_UNIX)
conn.connect(sys.argv[sys.argv.index('--socket') + 1])
print(os.getpid(), flush=True)
time.sleep(60)
"""
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as sockets:
        try:
            with pytest.raises(SimulatorFault, match="Startup IPC"):
                LeaderboardEnv(worker_command=[sys.executable, "-c", client], ipc_dir=tmp_path,
                                socket_dir=sockets, contract=contract_for(USB), reset_episode="fixture",
                                initialization="task-default", device="cuda:0", cpu_ids=None,
                                kit_args="", max_steps=None, timeout=0.5)
        except PermissionError:
            pytest.skip("Unix socket binding is unavailable")
    assert time.monotonic() - start < 4
    archive = next(tmp_path.glob("worker_failures/*/failure.json"))
    assert json.loads(archive.read_text())["fault_reason"] == "startup_timeout"
    with pytest.raises(ProcessLookupError):
        os.kill(int(next(tmp_path.glob("*.log")).read_text()), 0)


def test_slow_sigkill_reaped_without_masking_error(monkeypatch, caplog):
    pending = PendingExits()
    cancel = threading.Event()
    signals = []
    # Hold a real child until EOF to emulate delayed kernel teardown. Shorten
    # only the synchronous waits, leaving the background waiter unchanged.
    cmd = [sys.executable, "-c", "import sys; sys.stdin.read()", "--auth", "secret"]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, start_new_session=True) as process:
        wait = process.wait
        monkeypatch.setattr(process, "wait", lambda timeout=None: wait(0 if timeout is not None else None))
        monkeypatch.setattr(os, "killpg", lambda pid, sig: signals.append((pid, sig)))
        with pytest.raises(ValueError, match="original"):
            try:
                raise ValueError("original")
            finally:
                reap(process, 6, label="simulator", pending=pending)
        assert signals == [(process.pid, signal.SIGTERM), (process.pid, signal.SIGKILL)]
        assert f"simulator pid={process.pid}" in caplog.text and "state=" in caplog.text
        assert "secret" not in caplog.text
        with pytest.raises(ShutdownTimeout, match=f"pid={process.pid}"):
            pending.wait(cancel, timeout=0)
        cancel.set()
        with pytest.raises(CancelledError):
            pending.wait(cancel)
        cancel.clear()
        process.stdin.close()
        pending.wait(cancel, timeout=2)
        assert process.returncode == 0 and not pending.children


def test_stalled_worker_detects_parent_disconnect():
    script = """import sys, threading, time
from tools.training.common.sim.sim_worker import _watch_parent
print('ready', flush=True)
_watch_parent(int(sys.argv[1]), threading.Event(), grace=0.1)
time.sleep(30)
"""
    parent, child = socket.socketpair()
    with parent, child:
        fd = child.fileno()
        with subprocess.Popen([sys.executable, "-c", script, str(fd)], pass_fds=(fd,),
                              stdout=subprocess.PIPE) as worker:
            try:
                assert worker.stdout.readline() == b"ready\n"
                try:
                    parent.sendall(b"request")
                except PermissionError:
                    pytest.skip("Local socket writes are unavailable")
                with pytest.raises(subprocess.TimeoutExpired):
                    worker.wait(timeout=0.25)
                parent.close()
                assert worker.wait(timeout=2) == 1
            finally:
                if worker.poll() is None:
                    worker.kill()


def test_served_reset_options():
    def env(**kwargs):
        return {"kwargs": {"make_env_kwargs": kwargs}}

    expected = env(initialization="task-default", max_steps=None, reset_episode="fixture")
    validate_reset_options(env(reset_episode="fixture"), expected)
    for changed in (dict(initialization="demo"), dict(max_steps=2), dict(reset_episode="wrong")):
        with pytest.raises(ValueError, match=next(iter(changed))):
            validate_reset_options(env(**{"reset_episode": "fixture", **changed}), expected)


@pytest.mark.parametrize("case", [CASES[0], CASES[-1]])
def test_control_semantics_and_public_observations(case):
    c = contract_for(case["task"])
    validate_worker(descriptor(case), case, {})
    validate_worker(dict(descriptor(case), fps=30.0), case, {})
    assert "midpoint" in sim_settings(case["task"], contract=c)["semantics"]
    assert c["dim"] == len(c["sides"]) * 31
    assert c["feature_names"]["action"] == c["feature_names"]["observation.state"]
    held = np.zeros((2, 29))
    held[:, 3] = 1
    held[1, 1] = 1.25
    fake = SimpleNamespace(contract=c, active_sides=c["sides"], _held_action=held,
                           _policy_frame=lambda: np.eye(4))
    action = state(len(c["sides"]))
    action[0], action[22] = .123, .789
    full = UnifiedEnv._convert_action(fake, action).reshape(2, 29)
    assert full[0, 0] == pytest.approx(.789) and full[0, 7] == pytest.approx(.123)
    if len(c["sides"]) == 1:
        np.testing.assert_array_equal(full[1], held[1])
    else:
        assert full[1, 1] == 0
    reset = reset_message(case, "opaque", {})
    obs = observation(case)
    # Even if the simulator carries private tactile fields, Vision receives none of them.
    obs.update(finger_wrench=object(), deform_map=object())
    buffers = public_buffers(reset, obs)
    header = observation_header(reset, 0)
    assert header["sample_ticks"] == header["sample_valid"] == {}
    validate_observation(reset, header, buffers)
    assert [b["name"] for b in header["buffers"]] == (
        ["proprioception", "ego"] if case["task"] == CABINET else ["proprioception", "ego", "wrist_right"])
    assert not any(k in reset for k in ("task", "episode_id", "physics_seed", "object_pose", "fixture_sha256"))
    for key, value in (("fixture_sha256", "other"), ("initialization", "demo"), ("signature", "world"),
                       ("physics_hz", 60), ("tactile_hz", {"finger_wrench": 120}), ("cameras", [])):
        desc = descriptor(case)
        desc["effective"][key] = value
        with pytest.raises(ValueError):
            validate_worker(desc, case, {})
    for key, value in (("fps", 60), ("episode_steps", 3), ("task_description", "wrong"), ("action_dim", 30)):
        with pytest.raises(ValueError):
            validate_worker(dict(descriptor(case), **{key: value}), case, {})


def test_tactile_layout_and_freshness():
    case = CASES[0]
    reset = reset_message(case, "opaque", {"finger_wrench": 30, "deform_map": 30})
    obs = observation(case)
    window = TactileWindow(reset["tactile_hz"], reset["sides"])
    fields = dict(finger_wrench=np.ones((2, 5, 6), np.float32), contact_sim_time=1.25, tactile_sim_time=1.25,
                  tactile=np.broadcast_to(np.arange(5, dtype=np.float32)[None, :, None, None], (2, 5, 240, 240)),
                  contact_report_fresh=np.array([[True, False, True, True, False]] * 2))
    obs.update(window.boundary(0, 1.25, fields))
    buffers = public_buffers(reset, obs)
    header = observation_header(reset, 0)
    validate_observation(reset, header, buffers)
    assert bytes(buffers[-1]) == bytes(buffers[-3]) == bytes([1, 0, 1, 1, 0])
    assert np.frombuffer(buffers[-4], "u1")[::240 * 240].tolist() == [0, 116, 150, 183, 216]
    with pytest.raises(ValueError, match="tactile"):
        public_buffers(reset, dict(obs, deform_map=obs["deform_map"].astype(np.float32)))
    obs["finger_wrench"] = obs["finger_wrench"].swapaxes(-1, -2)
    with pytest.raises(ValueError, match="tactile"):
        public_buffers(reset, obs)


@pytest.mark.parametrize("hz", [30, 60, 120])
@pytest.mark.parametrize("case", [CASES[0], CASES[-1]])
def test_independent_wrench_clock_and_padding(hz, case):
    reset = reset_message(case, "fresh-session", {"finger_wrench": hz})
    window = TactileWindow(reset["tactile_hz"], reset["sides"])
    clock = 0.4166666884
    n = hz // 30

    def sample(t):
        return dict(finger_wrench=np.full((2, 5, 6), t + 1, np.float32),
                    contact_sim_time=clock + t / 120,
                    contact_report_fresh=np.full((2, 5), t % 3 != 0, bool))

    for _ in range(2):
        for tick in range(9):
            if tick % 4:
                window.substep(tick, SimpleNamespace(read_wrench=lambda: sample(tick)))
                continue
            data = window.boundary(tick, clock + tick / 120, sample(tick))
            header = observation_header(reset, tick // 4)
            validate_observation(reset, header, public_buffers(reset, dict(observation(case), **data)))
            ticks = header["sample_ticks"]["finger_wrench"]
            assert ticks == ([None] * (n - 1) + [0] if tick == 0 else list(range(tick - 4 + 4 // n, tick + 1, 4 // n)))
            assert header["sample_valid"]["finger_wrench"] == [t is not None for t in ticks]
            assert data["finger_wrench"][:, 0, 0, 0].tolist() == [0 if t is None else t + 1 for t in ticks]
            assert data["finger_wrench_fresh"][:, 0, 0].tolist() == [t is not None and t % 3 != 0 for t in ticks]
        window.substep(9, SimpleNamespace(read_wrench=lambda: sample(9)))
    with pytest.raises(SimulatorFault, match="clock"):
        window.boundary(12, clock + 12 / 120, sample(11))


def test_reject_missing_or_repeated_substep():
    window = TactileWindow({"finger_wrench": 120}, ["right"])
    fields = dict(finger_wrench=np.zeros((2, 5, 6), np.float32), contact_sim_time=0,
                  contact_report_fresh=np.ones((2, 5), bool))
    window.boundary(0, 0, fields)
    sensor = SimpleNamespace(read_wrench=lambda: dict(fields, contact_sim_time=1 / 120))
    window.substep(1, sensor)
    with pytest.raises(SimulatorFault, match="Repeated"):
        window.substep(1, sensor)
    with pytest.raises(SimulatorFault, match="Missing"):
        window.boundary(4, 4 / 120, dict(fields, contact_sim_time=4 / 120))


@pytest.mark.parametrize("map_hz", [30, 60, 120])
@pytest.mark.parametrize("wrench_hz", [30, 60, 120])
def test_independent_tactile_sampling(map_hz, wrench_hz):
    fmt = dict(encoding="mm", compression="none")
    window = TactileWindow({"finger_wrench": wrench_hz, "deform_map": map_hz}, ["right", "left"], deform=fmt)
    reset = reset_message(CASES[-1], "mixed", window.rates, deform=fmt)

    def fields(t):
        return dict(finger_wrench=np.full((2, 5, 6), t, np.float32),
                    tactile=np.full((2, 5, 240, 240), t, np.float32), tactile_sim_time=t/120,
                    contact_report_fresh=np.ones((2, 5), bool), contact_sim_time=t/120)

    initial = window.boundary(0, 0., dict(fields(0), tactile=np.ones((2, 5, 240, 240), np.float32)))
    valid = [False] * (map_hz // 30 - 1) + [True]
    assert observation_header(reset, 0)["sample_valid"]["deform_map"] == valid
    assert initial["deform_map_fresh"][:, 0, 0].tolist() == valid
    assert not initial["deform_map"][:-1].any() and initial["deform_map"][-1].all()
    depths, forces = [], []
    for t in (1, 2, 3):
        sensor = SimpleNamespace(read=lambda: depths.append(t) or fields(t),
                                 read_wrench=lambda: forces.append(t) or fields(t))
        window.substep(t, sensor)
    obs = window.boundary(4, 4 / 120, fields(4))
    ticks = {30: [4], 60: [2, 4], 120: [1, 2, 3, 4]}
    assert depths == ticks[map_hz][:-1]
    assert forces == [t for t in ticks[wrench_hz][:-1] if t not in depths]
    assert observation_header(reset, 1)["sample_ticks"]["deform_map"] == ticks[map_hz]
    assert obs["deform_map"][:, 0, 0, 0, 0].tolist() == ticks[map_hz]
    assert obs["finger_wrench"][:, 0, 0, 0].tolist() == ticks[wrench_hz]


def test_wrench_replay_rejects_trajectory_clock_force_or_freshness_drift():
    episode = SimpleNamespace(ticks=np.array([0, 4, 8]), metadata={"success_sim_time": 6/120})
    samples = dict(contact_sim_time=np.arange(9)/120, finger_wrench=np.zeros((9, 2, 5, 6), np.float32),
                   contact_report_fresh=np.ones((9, 2, 5), bool))
    source = {k: v[[0, 4]].copy() for k, v in samples.items()}
    completion = dict(success_sim_time=6/120, replay_validation={"passed": True})
    assert compare(episode, source, samples, completion)["status"] == "matched"
    for key in samples:
        modified = {k: v.copy() for k, v in source.items()}
        modified[key][1] = 0 if key == "contact_report_fresh" else 1
        assert compare(episode, modified, samples, completion)["status"] == "not_reproduced"
    for bad in (dict(completion, success_sim_time=7/120), dict(completion, replay_validation={"passed": False})):
        assert compare(episode, source, samples, bad)["status"] == "not_reproduced"
    samples["contact_sim_time"][3] = samples["contact_sim_time"][2]
    with pytest.raises(ValueError, match="discontinuous"):
        compare(episode, source, samples, completion)


@pytest.mark.parametrize("hz", [30, 60, 120])
@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("encoding", [TACMAP_ENCODING, "mm"])
def test_deform_encoding_survives_policy_transport(tmp_path, hz, compressed, encoding):
    import hashlib

    rates = {"deform_map": hz}
    fmt = dict(encoding=encoding, compression="lz4" if compressed else "none")
    case = CASES[0]
    window = TactileWindow(rates, ["right"], deform=fmt)
    mm = np.zeros((hz // 30, 1, 5, 240, 240), np.float32)
    for i, frame in enumerate(mm):
        frame[0, i, 100:110, :] = np.linspace(0, 8, 240) + i * 0.0001
    # The dataset converts each time sample independently. Compare the complete window in the policy.
    gray = encoding == TACMAP_ENCODING
    reference = np.stack([tacmap_image(frame) for frame in mm]) if gray else mm
    expected = hashlib.sha256(reference.tobytes()).hexdigest()
    factory = scripted_policy(tmp_path, f"""import hashlib
assert self.hello["deform_format"] == self.episode["deform_format"] == {fmt!r}
assert hashlib.sha256(buffers["deform_map"]).hexdigest() == {expected!r}
return act""", mode="sync", rates=rates, deform=fmt)
    obs = observation(case)
    obs.update(deform_map=window.encode_map(mm), deform_map_fresh=np.ones(mm.shape[:3], bool))
    with closing(factory()) as policy:
        policy.start(case)
        spec = observation_header(policy.reset, 1)["buffers"][-2]
        assert spec["shape"] == list(mm.shape)
        assert spec["dtype"] == ("u1" if gray else "<f4")
        assert spec["unit"] == ("gray_level" if gray else "mm")
        assert spec["encoding"] == encoding and spec["wire_compression"] == fmt["compression"]
        buffers = public_buffers(policy.reset, obs)
        if compressed:
            assert buffers[-2].nbytes < reference.nbytes
            with pytest.raises(ValueError, match="compressed"):
                validate_payload(spec, b"\xff" * 10)
        else:
            assert buffers[-2].nbytes == reference.nbytes
        policy.action(1, buffers)
        policy.end()
    run = dict(FULL_RUN, delivered_hz=rates, used_hz=rates, **window.format)
    validate_run(run, Suite())
    for invalid in (dict(encoding=encoding, compression="jpeg"), dict(encoding="int8", compression="lz4")):
        with pytest.raises(ValueError):
            validate_run(dict(run, deform_format=invalid), Suite())
        with pytest.raises(ValueError):
            TactileWindow(rates, ["right"], deform=invalid)


def test_reject_policy_map_format_different_from_run(tmp_path):
    cancel = threading.Event()
    rates = {"deform_map": 60}
    policy = policy_factory(tmp_path, cancel, rates=rates)
    run = dict(RUN, delivered_hz=rates, deform_format=dict(encoding="mm", compression="none"))
    slot = Slot(lambda case: pytest.fail("Worker should not start"), policy, cancel)
    row, = run_episodes(CASES[:1], run, tmp_path / "mismatch", [slot], cancel)
    assert row["outcome"] is None and row["termination_reason"] == "invalid_config" and row["elapsed_ticks"] == 0


def test_reject_unisolated_private_evaluation_and_mismatched_launcher(tmp_path):
    private = Suite((11, 12, 13))
    cancel = threading.Event()
    with pytest.raises(ValueError, match="requires Bubblewrap"):
        evaluate([next(manifest("sync", suite=private))], dict(RUN, suite=private.name),
                 tmp_path / "private", [None], cancel, suite=private)
    slot = Slot(lambda case: pytest.fail("Unexpected worker start"), policy_factory(tmp_path, cancel), cancel)
    row, = run_episodes(CASES[:1], dict(RUN, isolation="bubblewrap"), tmp_path / "wrong", [slot], cancel)
    assert row["outcome"] is None and row["termination_reason"] == "invalid_config" and not row["elapsed_ticks"]


def test_pairs_and_shards_cover_all_tasks():
    tasks = sorted({c["task"] for c in manifest("sync")})
    parts = [select_cases(tasks, "paired", 75, i, 3) for i in range(3)]
    assert sum(map(len, parts)) == len({c["episode_id"] for part in parts for c in part}) == 2700
    for part in parts:
        assert len({c["pair_id"] for c in part}) * 2 == len(part)
    subset = select_cases(tasks, "paired", 1, 0, 1)
    delayed = select_cases(tasks, "paired", 1, 0, 1, mode=ASYNC)
    for normal, other in zip(subset, delayed, strict=True):
        assert normal["episode_id"] != other["episode_id"]
        assert dict(normal, mode=ASYNC, episode_id=other["episode_id"]) == other
    assert len(subset) == 36
    assert sorted(c["episode_id"] for c in subset) == sorted(
        c["episode_id"] for i in range(4) for c in select_cases(tasks, "paired", 1, i, 4))
    for case in subset:
        desc = descriptor(case)
        validate_worker(desc, case, {})
        msg = reset_message(case, "test", {})
        assert (msg["instruction"] != desc["task_description"]) == (case["condition"] == "randomized")
        assert msg["cameras"] == case["cameras"]
        assert len(msg["sides"]) * 31 == desc["action_dim"]
        assert not set(msg) & {"condition", "visual_seed", "language_seed", "pair_id"}


@pytest.mark.parametrize("tier,size", [("quick", 360), ("core", 900), ("full", 2700)])
def test_scored_report_requires_all_shards_and_no_errors(tier, size):
    run = dict(FULL_RUN, evaluation=tier)
    table = {case["episode_id"]: case for case in manifest("sync", tier=tier)}
    run_hash = digest(run)
    rows = [result(c, run_hash, 1, "task_success" if c["condition"] == "standard" else "max_steps",
                   c["limit_ticks"], 2, 3 * MS, timing={"latency_ns": [MS, 2 * MS]}) for shard in (1, 0)
            for c in manifest("sync", tier=tier, shard=shard, shards=2)]
    summary = report(run, rows, table)
    assert set(summary) == {"model", "evaluation", "results", "breakdown", "performance", "diagnostics"}
    assert summary["results"] == dict(episodes=size, success=size // 2, failure=size // 2, mean=.5,
                                      std=0 if tier == "full" else None)
    assert summary["evaluation"]["eligible"] == (tier != "quick")
    assert summary["performance"]["inference_count"] == 2 * size
    assert summary["performance"]["latency_ms"] == dict(mean=1.5, p50=1, p95=2, p99=2)
    assert summary["breakdown"]["by_condition"]["randomized"]["failure"] == size // 2
    assert "max_steps" not in json.dumps(summary)
    shard = report(run, rows[:-2], table)
    assert shard["results"]["mean"] is None and shard["diagnostics"]["missing_episodes"] == 2
    rows[-1].update(outcome=None, termination_reason="simulator_fault", first_success_tick=None, timing=None)
    partial = report(run, rows, table)
    assert partial["results"]["mean"] is None and partial["diagnostics"]["unresolved_episodes"] == 1
    assert partial["results"]["success"] + partial["results"]["failure"] == size - 1


def test_progress_tracks_parallel_workers_and_ignores_cold_start(tmp_path, monkeypatch):
    from tools.leaderboard import progress

    now = 100
    monkeypatch.setattr(progress, "time", SimpleNamespace(monotonic=lambda: now, time=time.time, strftime=time.strftime))
    suite = Suite((10101, 20202, 30303))
    cases = select_cases([USB], "standard", 6, 0, 1, suite=suite)
    slots = [Slot(None, None, threading.Event()) for _ in range(2)]
    monitor = Progress(tmp_path, dict(RUN, suite=suite.name), cases, slots, "off", debug_steps=60)
    monitor.schedule([cases[::2], cases[1::2]])
    for i, slot in enumerate(slots):
        slot.index = i
        monitor.begin(slot, cases[i], 1)
    log = tmp_path / "sim.log"
    log.write_text("ISAAC_STAGE 100.1 123 renderer_startup\n")
    slots[0].state.attach(log)
    slots[0].state.phase = "starting_simulator"
    slots[1].state.phase = "running"
    slots[1].started_ns = now * 10**9
    slots[1].ticks, slots[1].count, slots[1].latency = 120, 30, 60 * MS
    now += 2
    data = monitor.snapshot()
    a, b = data["workers"]
    assert a["status"] == "preparing_renderer" and data["eta_s"] is None
    assert b["step"] == 30 and b["max_steps"] == 60 and b["inference_ms"] == 2 and b["rtf"] == .5
    assert "10101" not in json.dumps(data) and "Episode 2/6" in "\n".join(lines(data))
    now += 70
    slots[1].policy = SimpleNamespace(prediction=(now - 65, now - 5))
    assert "predicting for 65s, heartbeat 5s ago" in "\n".join(lines(monitor.snapshot()))
    for i, slot in enumerate(slots):
        row = dict(attempt=1, outcome=("success", "failure")[i], elapsed_ticks=240)
        monitor.finish(slot, cases[i], dict(result=row, rollout_ns=(i + 1) * 4 * 10**9), False)
    data = monitor.snapshot()
    assert data["running_success_rate"] == data["by_condition"]["standard"] == .5
    assert data["by_condition"]["randomized"] is None and data["eta_s"] == 16


def test_recording_captures_contact_between_samples_and_partial_success(tmp_path):
    from dexjoco2_common.leaderboard.trajectories import check_metadata, decode, identity, local_block
    from tools.leaderboard.recording import capture

    case = next(manifest("sync", tasks=[USB]))
    recipe = dict(type="scene_layout", layout=dict(task=USB, seed=case["physics_seed"]))
    settings = dict(object_pose_paths=["/World/USB", "/World/Laptop"])
    pose = [[0, 0, 0, 1, 0, 0, 0]] * 2
    fields = dict(robot_joint_position=np.zeros((2, 29)).tolist(), wrist_pose=pose, object_pose=pose,
                  bottom_contact=False, contact_duration=0., insertion_guide_state=[0.] * 6, finger_wrench="private")
    events = [dict(event="reset_requested", step=0, task=USB, seed=case["physics_seed"], host="private"),
              dict(event="observation", step=0, fields=fields),
              dict(event="reset_complete", step=0, recipe=recipe, world_from_midpoint=np.eye(4).tolist()),
              dict(event="judgement", step=0, settings=settings)]
    for step in range(1, 18):
        events.extend([dict(event="policy_action", step=step, action=state(1).tolist()),
                       dict(event="physics_request", step=step, physics_tick=4 * (step-1)),
                       dict(event="observation", step=step, fields=dict(fields, bottom_contact=step == 2)),
                       dict(event="episode_end" if step == 17 else "transition", step=step,
                            physics_steps=1 if step == 17 else 4, success=step == 17)])
    path = tmp_path / "trace.jsonl"
    path.write_text("".join(json.dumps(e) + "\n" for e in events))
    row = result(case, digest(RUN), 2, "task_success", 65, 17, 17 * MS, timing=dict(latency_ns=[MS] * 17))
    record = dict(result=row, reset=dict(recipe_sha256=digest(recipe), judgement_sha256=digest(settings)))
    record.update(capture(SimpleNamespace(trace_path=path), case, record))
    meta = dict(record["replay"], **identity(case, row, 0))
    check_metadata(meta, case, row, 0, {})
    assert "private" not in json.dumps(meta) and [f["tick"] for f in meta["frames"]] == [0, 8, 12, 60, 65]
    actions, states, poses = decode(case, meta, local_block(record))
    assert len(actions) == 17 and len(states) == len(poses) == 5
    with pytest.raises(ValueError, match="mismatched attempt"):
        local_block(dict(record, result=dict(row, attempt=1)))


def test_extend_reuses_only_verified_matching_episodes(tmp_path, monkeypatch):
    from dexjoco2_common.leaderboard.trajectories import pack

    cancel = threading.Event()
    slot = Slot(None, None, cancel)
    executed = []

    def rollout(case, run, debug_steps, output):
        executed.append(case["episode_id"])
        if run["evaluation"] == "core" and len(executed) == 1:
            cancel.set()
        slot.reset_info = dict(seed=case["physics_seed"], recipe_sha256=digest({}), judgement_sha256=digest(case["task"]))
        pin(output / "pairs" / (digest(case["pair_id"]) + ".json"), slot.reset_info)
        slot.ticks = slot.count = 1
        slot.latency = MS
        slot.timing = {"latency_ns": [MS]}
        return "task_success"

    monkeypatch.setattr(slot, "rollout", rollout)

    def capture(env, case, record):
        return pack([[1.]], [[2.]], [[3.]], [], 0, None, dict(recipe={}, world_from_midpoint=[]), record, [])

    monkeypatch.setattr("tools.leaderboard.evaluator.capture", capture)
    env = {"cpu": "test"}
    source, target = tmp_path / "quick", tmp_path / "core"
    quick = dict(FULL_RUN, evaluation="quick", environment_sha256=digest(env))
    core = dict(quick, evaluation="core")
    evaluate(list(manifest("sync", tier="quick")), quick, source, [slot], cancel, environment=env)
    text = (source / "report.md").read_text()
    assert "Overall 100.00%" in text and "| insert_usb | 20 | 20 | 0 |" in text and "±" not in text
    group = [c for c in manifest("sync", tier="core", tasks=[USB]) if c["pair_index"] in (0, 10)]
    executed.clear()
    with pytest.raises(CancelledError):
        evaluate(group, core, target, [slot], cancel, environment=env, extend_from=source)
    progress = json.loads((target / "progress.json").read_text())
    assert progress["status"] == "interrupted" and progress["completed"] == 3 and progress["reused"] == 2
    journal = f"attempts/{digest(group[0])}/1.json"
    assert json.loads((target / journal).read_text())["trajectory"] == json.loads((source / journal).read_text())["trajectory"]
    cancel.clear()
    for resumed in (1, 2):
        rows = run_episodes(group, core, target, [slot], cancel, environment=env, extend_from=source)
        progress = json.loads((target / "progress.json").read_text())
        assert progress["status"] == "completed" and progress["completed"] == 4 and progress["eta_s"] == 0
        assert (progress["resumed"], progress["reused"], progress["executed"]) == (resumed, 2, 2 - resumed)
        assert len(rows) == 4 and all(r["run_sha256"] == digest(core) for r in rows)
        assert executed == [c["episode_id"] for c in group[2:]]
        local = json.loads((target / "report.json").read_text())["performance"]["local"]
        assert local["executed_episodes"] == local["reused_episodes"] == 2
        sessions = list((target / "sessions").glob("*.json"))
        assert len(sessions) == 2 and local["wall_time_s"] == sum(int(p.read_text()) for p in sessions) / 1e9
        assert local["episodes_per_hour"] == 7200 / local["wall_time_s"]
    with pytest.raises(ValueError, match="differs"):
        evaluate(group, dict(core, system_id="new"), tmp_path / "bad", [slot], cancel,
                 environment=env, extend_from=source)
    (source / "pairs" / (digest(group[0]["pair_id"]) + ".json")).write_text("{}")
    with pytest.raises(ValueError, match="Pair settings"):
        evaluate(group, core, tmp_path / "tampered", [slot], cancel, environment=env, extend_from=source)


def test_full_run_rejects_debug_cap_missing_pair_or_unsupported_rate(tmp_path):
    run = FULL_RUN
    pair = select_cases([USB], "paired", 1, 0, 1)
    for cases, config, cap in ((pair, run, 3), (pair[:1], run, None),
                               (pair, dict(run, delivered_hz={"deform_map": 90}), None)):
        with pytest.raises(ValueError):
            evaluate(cases, config, tmp_path / "full", [None], threading.Event(), debug_steps=cap)


@pytest.mark.parametrize("drift", [None, "recipe_sha256", "judgement_sha256"])
def test_compare_pair_before_policy_action_and_resume(tmp_path, drift):
    cases = select_cases([USB], "paired", 1, 0, 1)
    history = {}
    cancel = threading.Event()
    out = tmp_path / "pair"

    class PairWorker(Worker):
        def reset(self, *, seed):
            obs, ack = super().reset(seed=seed)
            if drift and self.case["condition"] == "randomized":
                ack[drift] = digest("changed")
            return obs, ack

    factory = partial(PairWorker, history=history, failures={})
    slot = Slot(factory, policy_factory(tmp_path, cancel), cancel)
    rows = run_episodes(cases, RUN, out, [slot], cancel)
    attempts = history[cases[0]["physics_seed"]]
    assert list(map(len, attempts)) == [2, 0 if drift else 2]
    report = json.loads((out / "report.json").read_text())
    assert report["results"]["success"] == (1 if drift else 2)
    assert report["results"]["mean"] is None and not report["breakdown"]
    assert report["diagnostics"]["invalid_configs"] == int(bool(drift))
    assert "No score" in (out / "report.md").read_text()
    assert run_episodes(cases, RUN, out, [slot], cancel) == rows
    assert len(attempts) == 2
    next((out / "pairs").glob("*.json")).write_text("{}")
    with pytest.raises(ValueError, match="Pair settings"):
        evaluate(cases, RUN, out, [slot], cancel)


@pytest.mark.parametrize("success_tick", [1, 4, None])
def test_first_success_precedes_step_limit_on_last_control_step(monkeypatch, success_tick):
    from tools.training.common.sim import dexjoco_env

    monkeypatch.setattr(dexjoco_env, "_APP", SimpleNamespace(is_running=lambda: True))
    state = SimpleNamespace(succeed=False, done=False, truncated=False)

    def advance(task, action, *, stop_condition):
        for tick in range(1, 5):
            task.state.succeed = tick == success_tick
            if stop_condition():
                return tick
        return 4

    env = UnifiedEnv.__new__(UnifiedEnv)
    env.leaderboard = env._ready = True
    env.sensors = {}
    env._closed = env._finished = False
    env._row, env._max_episode_steps = 539, 540
    env.native_task = SimpleNamespace(state=state, info=dict)
    env._reset_seed_used = 0
    env.session = SimpleNamespace(step=advance)
    env._convert_action = lambda action: action
    env._observation = dict
    _, _, terminated, truncated, info = env.step(None)
    assert info["executed_physics_steps"] == (success_tick or 4)
    assert info["is_success"] == terminated == (success_tick is not None)
    assert truncated == (success_tick is None)


def test_two_policy_processes_retry_independently_and_resume(tmp_path, capsys):
    cancel = threading.Event()
    cases = [CASES[0], CASES[-1], CASES[1]]
    first = cases[0]["physics_seed"]
    factory = scripted_policy(tmp_path, "import random\nact[0][0] = random.random()\nreturn act",
                              mode="sync", cancel=cancel)

    def collect(output, slots, failures, progress="off"):
        history = {}
        workers = []

        def start(case):
            workers.append(Worker(case, history, failures))
            return workers[-1]

        pool = [Slot(start, factory, cancel) for _ in range(slots)]
        rows = run_episodes(cases, RUN, output, pool, cancel, progress=progress)
        assert all(w.closed for w in workers)
        assert all(row["outcome"] == "success" and row["elapsed_ticks"] == 5 for row in rows)
        return history, rows

    baseline, _ = collect(tmp_path / "one", 1, {})
    out = tmp_path / "multi"
    assert not capsys.readouterr().out
    history, rows = collect(out, 2, {first: 1}, progress="plain")
    text = capsys.readouterr().out
    assert "retrying 2/3" in text and "recovered" in text and "Completed  3/3" in text and "\x1b" not in text
    assert sorted(r["attempt"] for r in rows) == [1, 1, 2]
    assert history[first][0] == history[first][1][:1]
    assert {k: v[-1] for k, v in baseline.items()} == {k: v[-1] for k, v in history.items()}
    assert len(list((out / "attempts").glob("*/*.json"))) == 4
    data = json.loads((out / "report.json").read_text())
    assert data["diagnostics"]["recovered_episodes"] == data["diagnostics"]["retries"] == 1
    progress = json.loads((out / "progress.json").read_text())
    assert progress["completed"] == progress["success"] == 3 and progress["retries"] == 1
    assert any("recovered" in e for e in progress["recent_events"])
    assert set(data["performance"]["local"]["rtf_by_slot"]) == {"0", "1"}
    # Simulate an interrupt after persisting the attempt but before publishing the final row.
    (out / "episodes" / (digest(cases[0]) + ".json")).unlink()
    assert collect(out, 4, {}) == ({}, rows)
    progress = json.loads((out / "progress.json").read_text())
    assert progress["resumed"] == 3 and progress["executed"] == progress["episodes_per_hour"] == 0
    with pytest.raises(ValueError, match="Resume"):
        evaluate(cases, dict(RUN, system_id="changed"), out, [Slot(None, None, cancel)], cancel)
    with pytest.raises(ValueError, match="unique"):
        evaluate(cases * 2, RUN, out, [Slot(None, None, cancel)], cancel)
    with pytest.raises(FileExistsError):
        publish(out / "results.jsonl", "duplicate")
    assert [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()] == rows
    with pytest.raises(ValueError):
        validate_run(RUN, Suite())


def test_blocked_scene_keeps_sibling_results_and_resumes(tmp_path, monkeypatch, caplog):
    cases = select_cases([USB, CABINET], "standard", 2, 0, 1)
    output = tmp_path / "run"
    cancel = threading.Event()
    history = {}
    worker = partial(Worker, history=history, failures={})
    factory = policy_factory(tmp_path, cancel)

    def blocked(case):
        if case["task"] == CABINET:
            raise ShutdownTimeout("simulator pid=123 still alive")
        return worker(case)

    # Reproduce a second TimeoutExpired in policy cleanup after the scene failed.
    def slow_policy():
        policy = factory()
        wait = policy.process.wait

        def delayed_wait(timeout=None):
            if timeout == 2:
                raise subprocess.TimeoutExpired(policy.process.args, timeout)
            return wait(timeout)

        monkeypatch.setattr(policy.process, "wait", delayed_wait)
        return policy

    slots = [Slot(blocked, slow_policy, cancel), Slot(worker, factory, cancel)]
    with pytest.raises(ShutdownTimeout, match="Slot 0: simulator pid=123"):
        evaluate(cases, RUN, output, slots, cancel)
    assert "policy pid=" in caplog.text
    assert not (output / "results.jsonl").exists()
    assert len(list((output / "episodes").glob("*.json"))) == 3
    assert not list((output / "attempts" / digest(cases[2])).glob("*.json"))
    progress = json.loads((output / "progress.json").read_text())
    assert [w["status"] for w in progress["workers"]] == ["blocked", "completed"]
    assert progress["unresolved"] == progress["retries"] == 0

    cancel.clear()
    history.clear()
    rows = run_episodes(cases, RUN, output, [Slot(worker, factory, cancel)], cancel)
    assert list(history) == [cases[2]["physics_seed"]]
    assert len(rows) == 4 and all(r["outcome"] == "success" and r["attempt"] == 1 for r in rows)


def test_retry_limit_invalid_configuration_and_debug_cap(tmp_path):
    case = CASES[0]
    cancel = threading.Event()
    history = {}
    factory = policy_factory(tmp_path, cancel)
    failures = {case["physics_seed"]: 20}
    start = partial(Worker, history=history, failures=failures)
    slot = Slot(start, factory, cancel)
    row, = run_episodes([case], RUN, tmp_path / "fault", [slot], cancel)
    assert row["attempt"] == 3 and row["outcome"] is None and row["termination_reason"] == "simulator_fault"
    assert row["elapsed_ticks"] == 0
    data = json.loads((tmp_path / "fault" / "report.json").read_text())
    assert data["diagnostics"]["simulator_faults"] == 3 and data["diagnostics"]["retries"] == 2
    assert data["diagnostics"]["simulator_faults_by_reason"] == {"unknown": 3}
    progress = json.loads((tmp_path / "fault" / "progress.json").read_text())
    assert progress["status"] == "failed" and progress["unresolved"] == 1 and progress["retries"] == 2
    assert progress["running_success_rate"] is None
    assert data["results"]["failure"] == data["diagnostics"]["recovered_episodes"] == 0
    assert failures[case["physics_seed"]] == 17

    def invalid(c):
        worker = Worker(c, history, {})
        worker.descriptor["episode_steps"] = 1
        return worker

    row, = run_episodes([case], RUN, tmp_path / "bad", [Slot(invalid, factory, cancel)], cancel)
    assert row["outcome"] is None and row["termination_reason"] == "invalid_config" and row["attempt"] == 1
    failures.clear()
    row, = run_episodes([case], RUN, tmp_path / "cap", [slot], cancel, debug_steps=1)
    assert row["outcome"] is None and row["termination_reason"] == "debug_truncation" and row["elapsed_ticks"] == 4
    data = json.loads((tmp_path / "cap" / "report.json").read_text())
    assert data["diagnostics"]["unresolved_episodes"] == data["results"]["failure"] == 0
    progress = json.loads((tmp_path / "cap" / "progress.json").read_text())
    assert progress["debug_stops"] == 1 and progress["running_success_rate"] is None


def test_dead_policy_is_not_a_simulator_fault(tmp_path):
    script = tmp_path / "exit.py"
    script.write_text("raise SystemExit(7)")
    cancel = threading.Event()
    slot = Slot(None, policy_factory(tmp_path, cancel, script), cancel)
    row, = run_episodes(CASES[:1], RUN, tmp_path / "dead", [slot], cancel)
    assert row["outcome"] is None and row["termination_reason"] == "policy_error" and row["attempt"] == 1


def test_async_process_lifetime_and_episode_reset(tmp_path):
    cases = select_cases([USB, CABINET], "standard", 1, 0, 1, mode=ASYNC)
    history = {}
    cancel = threading.Event()
    factory = scripted_policy(tmp_path, """assert header["step"] == 0
assert header["session"] == self.episode["session"]
print(self.hello["async_settings"]["reset"], header["session"], self.dim, flush=True)
act[0][0] = self.dim
return act * 50""", cancel=cancel)
    clients = []

    def launch():
        clients.append(factory())
        return clients[-1]

    slot = Slot(partial(Worker, history=history, failures={}, finish=4), launch, cancel)
    out = tmp_path / "run"
    rows = run_episodes(cases, ASYNC_RUN, out, [slot], cancel)
    assert len(clients) == 1 and clients[0].process.poll() is not None
    assert all(row["outcome"] == "success" and row["inference_count"] == 1 for row in rows)
    events = [line.split() for line in (tmp_path / "policy.log").read_text().splitlines()]
    assert [e[0] for e in events] == ["reuse_process"] * 2
    assert len({e[1] for e in events}) == 2
    assert [e[2] for e in events] == ["31", "62"]
    for case, dim in zip(cases, (31, 62), strict=True):
        actions, = history[case["physics_seed"]]
        assert actions[0] is None and all(a in (None, dim) for a in actions)
    assert json.loads((out / "report.json").read_text())["evaluation"]["async_settings"] == ASYNC_SETTINGS


def test_async_policy_error_discards_process_for_next_episode(tmp_path):
    cases = select_cases([USB, CABINET], "standard", 1, 0, 1, mode=ASYNC)
    cancel = threading.Event()
    factory = scripted_policy(tmp_path, """assert not hasattr(self, "seen")
self.seen = True
return [] if self.dim == 31 else act * 50""", cancel=cancel)
    slot = Slot(partial(Worker, history={}, failures={}), factory, cancel)
    rows = run_episodes(cases, ASYNC_RUN, tmp_path / "run", [slot], cancel)
    by_id = {row["episode_id"]: row for row in rows}
    failed, recovered = [by_id[case["episode_id"]] for case in cases]
    assert failed["termination_reason"] == "policy_error" and failed["attempt"] == 1
    assert recovered["outcome"] == "success"


def test_async_evaluation_retry_resume_and_trace(tmp_path):
    history = {}
    cancel = threading.Event()
    factory = scripted_policy(tmp_path, "time.sleep(.04)\nreturn act", cancel=cancel)
    seed = ASYNC_CASE["physics_seed"]
    slot = Slot(partial(Worker, history=history, failures={seed: 1}, finish=6), factory, cancel)
    out = tmp_path / "run"
    row, = run_episodes([ASYNC_CASE], ASYNC_RUN, out, [slot], cancel)
    assert row["attempt"] == 2 and row["outcome"] == "success" and row["first_success_tick"] == 21
    _, actions = history[seed]
    assert actions[:2] == [None, None] and len(actions) == 6
    t = row["timing"]
    assert t["held_steps"] >= 4 and min(t["latency_ns"]) >= 40 * MS
    assert timing_report([row])["rtf"] == 21 * 1e9 / (120 * t["wall_ns"])
    assert run_episodes([ASYNC_CASE], ASYNC_RUN, out, [slot], cancel) == [row] and len(history[seed]) == 2
    with pytest.raises(ValueError):
        evaluate([ASYNC_CASE], dict(ASYNC_RUN, mode="sync"), out, [slot], cancel)
    for k in ("wall_ns", "held_steps", "age_steps", "offered", "unused", "dropped_windows"):
        bad = dict(row, timing={**t, k: -1})
        with pytest.raises(ValueError):
            validate_result(bad, ASYNC_CASE, digest(ASYNC_RUN))
    impossible = dict(t, latency_ns=[200 * MS, 20 * MS], offered=2, held_steps=6,
                      age_steps=0, unused=2, wall_ns=300 * MS)
    with pytest.raises(ValueError, match="one Async channel"):
        invalid = dict(row, timing=impossible, inference_count=2, inference_ns=220 * MS)
        validate_result(invalid, ASYNC_CASE, digest(ASYNC_RUN))
    path = next((out / "attempts").glob("*/2.json"))
    record = json.loads(path.read_text())
    record["timeline"]["steps"][0] = [0, 0, 0]
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        evaluate([ASYNC_CASE], ASYNC_RUN, out, [slot], cancel)


@pytest.mark.parametrize("arms", [1, 2])
def test_async_overlap_interpolates_each_wrist_on_so3(arms):
    # Two opposite turns about Z. Linear interpolation of 6D would
    # collapse the axes at the halfway point of the right wrist.
    a = state(arms).reshape(arms, 31)
    b = a.copy()
    b[:, :25] = np.arange(1, arms + 1)[:, None]
    b[0, 25:] = [-1, 0, 0, 0, -1, 0]
    if arms == 2:
        b[1, 25:] = [0, -2, 0, 3, 1, 0]  # Unnormalized prediction for -90 degrees.
    result = np.array(blend_actions([a.ravel()] * 3, [b.ravel()] * 3)).reshape(3, arms, 31)
    for i, angle in enumerate([np.pi, -np.pi/2][:arms]):
        for j, w in enumerate([.25, .5, .75]):
            row = result[j, i]
            np.testing.assert_allclose(row[:25], w * (i + 1))
            c, s = np.cos(w * angle), np.sin(w * angle)
            np.testing.assert_allclose(row[25:], [c, s, 0, -s, c, 0], atol=1e-7)


def test_async_timestamp_alignment_blend_and_replay():
    t = Timeline(False, True, blend=blend_actions)
    for step in range(14):
        action, send = t.advance()
        assert send == (step in (0, 7))
        if send:
            stamp = step * 40 * MS
            t.request(step, stamp)
            chunk = np.tile(state(1), (30, 1))
            chunk[:, 0] = np.arange(30) + step
            chunk[:, 22] = int(step > 0)
            t.receive(stamp + 80 * MS, None, 0, chunk.tolist())
            t.complete(stamp + 80 * MS)
        if step < 3:
            assert action is None
        else:
            assert action[0] == pytest.approx(step)
            assert action[22] == pytest.approx(max(0, step - 9) / 21)
    assert t.pending[29][2][22] == pytest.approx(20/21)
    assert t.pending[30][2][22] == t.pending[36][2][22] == 1
    trace, m = t.finish(600 * MS)
    assert (m["expired"], m["blended"], m["replaced"], m["unused"]) == (6, 20, 0, 23)
    assert trace["steps"][10] == [1, 0, 3]
    assert trace["requests"][1]["windows"] == 7
    assert replay(trace, m["wall_ns"]) == m
    trace["requests"][1]["parts"][0]["blended"] = 0
    with pytest.raises(ValueError, match="Inconsistent action schedule"):
        replay(trace, m["wall_ns"])


def test_live_async_chunk_policy_replans_before_buffer_drains(tmp_path):
    actor = scripted_policy(tmp_path, """act[0][0] = header["step"]
return act * 30""")
    with closing(actor()) as policy:
        policy.start(ASYNC_CASE)
        obs = observation(ASYNC_CASE)
        start = time.monotonic_ns()
        with closing(AsyncLoop(policy, start)) as loop:
            actions = [loop.action(step, obs) for step in range(14)]
            trace, timing = loop.finish(time.monotonic_ns() - start)
        policy.end()
    first, second = trace["requests"]
    assert first["step"] == 0 and second["step"] == 7
    ready = second["parts"][0]["ready_step"]
    assert 0 < actions[ready][0] < 7
    assert timing["blended"] == 30 - ready
    assert replay(trace, timing["wall_ns"]) == timing


def test_streamed_action_ready_before_final_reply(tmp_path):
    actor = scripted_policy(tmp_path, """yield act
time.sleep(.09)
yield dict(protocol=header['protocol'], type='action', session=header['session'],
           observation_step=header['step'], target_step=header['step']+1, revision=2, actions=act*5)""")
    with closing(actor()) as policy:
        policy.start(ASYNC_CASE)
        obs = observation(ASYNC_CASE)
        origin = time.monotonic_ns()
        with closing(AsyncLoop(policy, origin)) as loop:
            assert loop.action(0, obs) is None
            for step in range(1, 6):
                loop.action(step, obs)
            trace, timing = loop.finish(time.monotonic_ns() - origin)
        first = trace["requests"][0]
        assert first["free_step"] >= 3
        ready = first["parts"][0]["ready_step"]
        assert ready < first["free_step"] and trace["steps"][ready] == [0, 0, 0]
        assert timing["expired"] >= 2
        assert policy.paused
        policy.end()
        assert policy.paused


@pytest.mark.parametrize("body", [
    "return dict(type='action', session='stale')", "return []",
    "time.sleep(2)\nreturn act", "yield act\ntime.sleep(2)\nyield act",
])
def test_policy_fault_does_not_score_or_retry(tmp_path, body):
    cancel = threading.Event()
    # The prediction deadline expires while the episode is still running.
    policy = scripted_policy(tmp_path, body, timeout=.15, heartbeat_timeout=.09, cancel=cancel)
    slot = Slot(partial(Worker, history={}, failures={}, finish=12), policy, cancel)
    row, = run_episodes([ASYNC_CASE], ASYNC_RUN, tmp_path / "run", [slot], cancel)
    assert row["outcome"] is None and row["termination_reason"] == "policy_error" and row["attempt"] == 1 and row["timing"] is None


@pytest.mark.parametrize("mode", ["sync", ASYNC])
def test_agent_heartbeat_keeps_long_predictions_alive(tmp_path, mode):
    body = "time.sleep(.35)\nreturn act" if mode == "sync" else "yield act\ntime.sleep(.35)\nyield act"
    actor = scripted_policy(tmp_path, body, mode=mode, timeout=0, heartbeat_timeout=.15)
    case = CASES[0] if mode == "sync" else ASYNC_CASE
    with closing(actor()) as policy:
        policy.start(case)
        obs = observation(case)
        if mode == "sync":
            assert policy.action(0, public_buffers(policy.reset, obs))
            assert policy.count == 1 and policy.total_ns >= 350 * MS
        else:
            origin = time.monotonic_ns()
            with closing(AsyncLoop(policy, origin)) as loop:
                loop.action(0, obs)
                loop._collect(None)
                trace, timing = loop.finish(time.monotonic_ns() - origin)
            assert len(trace["requests"][0]["parts"]) == 2
            assert timing["latency_ns"][0] >= 350 * MS
            assert replay(trace, timing["wall_ns"]) == timing
        policy.end()


@pytest.mark.parametrize("silent", [False, True])
def test_sync_deadline_and_silence_are_independent(tmp_path, silent):
    actor = scripted_policy(tmp_path, "time.sleep(.5)\nreturn act", mode="sync",
                            timeout=0 if silent else .25, heartbeat_timeout=.12)
    if silent:
        # Emulate a third-party policy that does not send heartbeats.
        path = tmp_path / "policy.py"
        path.write_text('import os\nos.environ.pop("DEXJOCO_HEARTBEAT_INTERVAL_S")\n' + path.read_text())
    with closing(actor()) as policy:
        policy.start(CASES[0])
        with pytest.raises(PolicyError, match="heartbeat" if silent else "--policy-timeout"):
            policy.action(0, public_buffers(policy.reset, observation(CASES[0])))


def test_heartbeat_must_match_current_prediction(tmp_path):
    actor = scripted_policy(tmp_path, """return dict(protocol=header['protocol'], type='heartbeat',
            session=header['session'], observation_step=header['step']+1)""", mode="sync")
    with closing(actor()) as policy:
        policy.start(CASES[0])
        with pytest.raises(PolicyError, match="Unexpected heartbeat"):
            policy.action(0, public_buffers(policy.reset, observation(CASES[0])))


@pytest.mark.parametrize("stream", [False, True])
def test_async_cancelled_prediction_preserves_result_and_replay(tmp_path, stream):
    cancel = threading.Event()
    cases = select_cases([USB, CABINET], "standard", 1, 0, 1, mode=ASYNC)
    body = ("yield act\ntime.sleep(30)" if stream else "time.sleep(30)\nreturn act")
    factory = scripted_policy(tmp_path, body, timeout=0, cancel=cancel)
    clients = []

    def launch():
        clients.append(factory())
        return clients[-1]

    class TerminalWorker(Worker):
        def step(self, action):
            obs, reward, done, cut, info = super().step(action)
            if self.case["task"] == USB:
                info["is_success"] = False
            return obs, reward, done, cut, info

    slot = Slot(partial(TerminalWorker, history={}, failures={}, finish=5), launch, cancel)
    output = tmp_path / "run"
    start = time.monotonic()
    rows = run_episodes(cases, ASYNC_RUN, output, [slot], cancel)
    assert time.monotonic() - start < 5
    assert len(clients) == 2 and all(c.process.poll() is not None for c in clients)
    assert {r["termination_reason"] for r in rows} == {"task_success", "task_failure"}
    for r in rows:
        t = r["timing"]
        assert r["inference_count"] == r["inference_ns"] == 0
        assert t["latency_ns"] == [] and 0 < t["cancelled_ns"] <= t["wall_ns"]
        assert t["offered"] == int(stream) and t["held_steps"] == 5 - int(stream)
        record = json.loads((output / "attempts" / r["case_sha256"] / "1.json").read_text())
        assert replay(record["timeline"], t["wall_ns"]) == t
        bad = dict(r, timing=dict(t, cancelled_ns=t["wall_ns"] + 1))
        with pytest.raises(ValueError):
            validate_result(bad, next(c for c in cases if c["episode_id"] == r["episode_id"]), digest(ASYNC_RUN))
    report = json.loads((output / "report.json").read_text())
    assert report["diagnostics"]["unresolved_episodes"] == 0
    assert report["performance"]["latency_ms"]["mean"] is None
    assert report["performance"]["async"]["cancelled_requests"] == 2
    assert report["performance"]["async"]["skipped_observations"] == 8
    assert run_episodes(cases, ASYNC_RUN, output, [slot], cancel) == rows and len(clients) == 2


def test_cancel_in_flight(tmp_path):
    cancel = threading.Event()
    with closing(scripted_policy(tmp_path, "time.sleep(10)\nreturn act", cancel=cancel)()) as policy:
        policy.start(ASYNC_CASE)
        with closing(AsyncLoop(policy, time.monotonic_ns())) as loop:
            loop.action(0, observation(ASYNC_CASE))
            cancel.set()
            with pytest.raises(CancelledError):
                loop.finish(1)


@pytest.mark.parametrize("compressed", [False, True])
def test_retain_tactile_windows_while_busy(tmp_path, compressed):
    rates = {"finger_wrench": 120, "deform_map": 60}
    fmt = dict(encoding="mm", compression="lz4" if compressed else "none")
    factory = scripted_policy(tmp_path, """import struct
step = header["step"]
if step == 0:
    assert header["sample_valid"]["finger_wrench"] == [False, False, False, True]
    time.sleep(.078)
else:
    n = min(step - getattr(self, "last", 0), 8)
    assert header["tactile_windows"] == n
    for name, stride, width in [("deform_map", 2, 240*240*5), ("finger_wrench", 1, 30)]:
        ticks = list(range((step-n)*4+stride, step*4+1, stride))
        assert header["sample_ticks"][name] == ticks
        assert [struct.unpack_from("<f", buffers[name], 4*width*i)[0] for i in range(len(ticks))] == [t%16 for t in ticks]
        assert list(buffers[name+"_fresh"][::5]) == [t%3 != 0 for t in ticks]
self.last = step
return act""", rates=rates, deform=fmt)

    def fields(t):
        return dict(tactile=np.full((2, 5, 240, 240), t%16, np.float32), contact_sim_time=t/120,
                    tactile_sim_time=t/120, finger_wrench=np.full((2, 5, 6), t%16, np.float32),
                    contact_report_fresh=np.full((2, 5), bool(t%3), bool))

    with closing(factory()) as policy:
        policy.start(ASYNC_CASE)
        obs = observation(ASYNC_CASE)
        window = TactileWindow(rates, ["right"], deform=fmt)
        origin = time.monotonic_ns()
        with closing(AsyncLoop(policy, origin)) as loop:
            obs.update(window.boundary(0, 0, fields(0)))
            loop.action(0, obs)
            loop._collect(None)
            free = loop.timeline.requests[0]["free_step"]
            assert free >= 3
            for tick in range(1, free*4+1):
                if tick % 4:
                    window.substep(tick, SimpleNamespace(read=lambda: fields(tick), read_wrench=lambda: fields(tick)))
                else:
                    obs.update(window.boundary(tick, tick/120, fields(tick)))
                    loop.action(tick//4, obs)
            trace, _ = loop.finish(time.monotonic_ns()-origin)
        assert [r["windows"] for r in trace["requests"]] == [1, min(free, ASYNC_SETTINGS["tactile_windows"])]
        policy.end()


@pytest.mark.skipif(os.getenv("DEXJOCO_TEST_BWRAP") != "1", reason="Requires unprivileged user namespaces")
def test_private_cases_and_resume_are_separate(tmp_path):
    suite = Suite((123, 456, 789))
    cases = select_cases([USB], "standard", 1, 0, 1, suite=suite, mode=ASYNC)
    assert len(cases) == 1 and cases[0]["seed"] == 123
    assert cases[0]["physics_seed"] != ASYNC_CASE["physics_seed"]
    cancel = threading.Event()
    history = {}
    factory = policy_factory(tmp_path, cancel, mode=ASYNC, isolated=True)
    slot = Slot(partial(Worker, history=history, failures={}), factory, cancel)
    run = dict(ASYNC_RUN, suite=suite.name, isolation="bubblewrap")
    out = tmp_path / "private"
    rows = run_episodes(cases, run, out, [slot], cancel, suite=suite)
    assert rows[0]["outcome"] == "success"
    assert run_episodes(cases, run, out, [slot], cancel, suite=suite) == rows
    assert len(history[cases[0]["physics_seed"]]) == 1
    with pytest.raises(ValueError):
        evaluate(cases, run, out, [slot], cancel)
    with pytest.raises(ValueError):
        evaluate([ASYNC_CASE], ASYNC_RUN, out, [slot], cancel)


@pytest.mark.skipif(os.environ.get("DEXJOCO_TEST_BWRAP") != "1", reason="Requires unprivileged user namespaces")
def test_isolated_policy_group_stops_between_requests(tmp_path):
    actor = scripted_policy(tmp_path, """import threading,sys
def background():
    while True:
        print("tick", file=sys.stderr, flush=True)
        time.sleep(.005)
threading.Thread(target=background, daemon=True).start()
time.sleep(.025)
return act""", isolated=True)
    with closing(actor()) as policy:
        policy.start(ASYNC_CASE)
        start = time.monotonic_ns()
        with closing(AsyncLoop(policy, start)) as loop:
            loop.action(0, observation(ASYNC_CASE))
            loop.finish(time.monotonic_ns() - start)
        time.sleep(.03)
        before = (tmp_path / "policy.log").read_text()
        time.sleep(.1)
        assert "tick" in before and (tmp_path / "policy.log").read_text() == before
        policy.end()
        time.sleep(.03)
        between = (tmp_path / "policy.log").read_text()
        time.sleep(.1)
        assert (tmp_path / "policy.log").read_text() == between
        policy.start(ASYNC_CASE)
        policy.end()
