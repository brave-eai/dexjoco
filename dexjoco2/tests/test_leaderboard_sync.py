"""CPU regressions for the evaluator. No Isaac app, training data or remote service."""

from concurrent.futures import CancelledError
from contextlib import closing
from functools import partial
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from dexjoco2_common.leaderboard.bundle import PROTOCOL, RULES, digest
from dexjoco2_common.leaderboard.manifest import Suite, manifest
from dexjoco2_common.leaderboard.protocol import reset_message, observation_header, validate_observation
from dexjoco2_common.leaderboard.scoring import validate_run
from dexjoco2_common.leaderboard.transport import Frames
from tools.leaderboard.evaluator import Slot, evaluate, publish
from tools.leaderboard.policy import PolicyClient, launch_command
from tools.leaderboard.simulation import contract_for, public_buffers, validate_worker
from tools.training.common.sim.dexjoco_env import UnifiedEnv
from tools.training.common.sim.envhub import IsaacProcessEnv, sim_settings
from tools.training.common.sim.seed_trace import SimulatorFault
from tools.training.common.lerobot_compat import validate_reset_options
from tools.repo.leaderboard_probe import partial_frame

USB = "insert_usb"
CABINET = "cabinet_retrieval"
CASES = [row for row in manifest("sync", tasks=[USB, CABINET]) if row["condition"] == "standard"]
RUN = dict(protocol=PROTOCOL, suite="public", mode="sync", suite_sha256=CASES[0]["suite_sha256"],
           system_id="test", delivered_hz={}, evaluation="diagnostic")


def state(n):
    return np.tile(np.array([0.] * 25 + [1., 0., 0., 0., 1., 0.], np.float32), n)


def observation(case):
    return dict(agent_pos=state(1 if case["task"] == USB else 2), object_pose="private",
                pixels={k: np.zeros((480, 640, 3), np.uint8) for k in ("ego", "wrist_left", "wrist_right")})


def descriptor(case):
    c = contract_for(case["task"])
    actual = dict(suite_sha256=case["suite_sha256"], fixture_sha256=case["fixture_sha256"],
                  initialization="task-default", signature=c["signature"], physics_hz=120, tactile_hz={},
                  cameras=c["cameras"], sides=c["sides"], tactile_method=RULES["tactile_method"])
    return dict(effective=actual, fps=30, action_dim=c["dim"], task_description=case["instruction"],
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
        return observation(self.case), dict(seed=seed, steps=self.descriptor["episode_steps"])

    def step(self, action):
        assert not self.closed
        self.actions.append(action[0])
        if self.failures.get(self.seed, 0):
            self.failures[self.seed] -= 1
            raise SimulatorFault("test fault")
        done = len(self.actions) == self.finish
        info = dict(is_success=done, metrics=dict(executed_physics_steps=1 if done else 4))
        return observation(self.case), 0, done, False, info

    def close(self):
        self.closed = True


def policy_factory(folder, cancel, script=None, *, isolated=False):
    cmd = launch_command(sys.executable, script, None, trusted_local=not isolated)
    return partial(PolicyClient, cmd, {}, folder / "policy.log", timeout=5, cancel=cancel)


def test_transport_partial_send_receive_and_eof():
    assert partial_frame()["deadline_enforced"]
    reader, writer = os.pipe()
    try:
        with pytest.raises(TimeoutError):
            Frames(writer).within(0.05).send_bytes(bytes(2**21))
    finally:
        os.close(reader)
        os.close(writer)
    for message, error in ((struct.pack("!i", 10) + b"x", EOFError),
                           (struct.pack("!i", -1), ValueError), (struct.pack("!i", 1025), ValueError)):
        reader, writer = os.pipe()
        os.write(writer, message)
        os.close(writer)
        try:
            with pytest.raises(error):
                Frames(reader).within(0.2).recv_bytes(1024)
        finally:
            os.close(reader)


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
                IsaacProcessEnv(worker_command=[sys.executable, "-c", client], ipc_dir=tmp_path,
                                socket_dir=sockets, contract=contract_for(USB), reset_episode="fixture",
                                initialization="task-default", device="cuda:0", cpu_ids=None,
                                kit_args="", max_steps=None, timeout=0.5)
        except PermissionError:
            pytest.skip("Unix socket binding is unavailable")
    assert time.monotonic() - start < 4
    with pytest.raises(ProcessLookupError):
        os.kill(int(next(tmp_path.glob("*.log")).read_text()), 0)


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
    buffers = public_buffers(reset, obs)
    header = observation_header(reset, 0)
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
    obs["finger_wrench.right"] = np.ones((5, 6), np.float32)
    for i, finger in enumerate(RULES["fingers"]):
        obs["tactile.right." + finger] = np.full((240, 240), i, np.float32)
    obs["contact_report_fresh"] = np.array([[True, False, True, True, False]])
    buffers = public_buffers(reset, obs)
    header = observation_header(reset, 0)
    validate_observation(reset, header, buffers)
    assert bytes(buffers[-1]) == bytes(buffers[-3]) == bytes([1, 0, 1, 1, 0])
    assert np.frombuffer(buffers[-4], "<f4")[::240 * 240].tolist() == list(range(5))
    obs["finger_wrench.right"] = obs["finger_wrench.right"].T
    with pytest.raises(ValueError, match="tactile"):
        public_buffers(reset, obs)


@pytest.mark.parametrize("success_tick", [1, 4, None])
def test_first_success_precedes_timeout_on_last_control_step(monkeypatch, success_tick):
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


def test_two_policy_processes_retry_independently_and_resume(tmp_path):
    script = tmp_path / "sample.py"
    script.write_text("""import random
from dexjoco2_common.leaderboard.service import Hold, serve
class Sample(Hold):
    def act(self, header, buffers):
        row = super().act(header, buffers)[0]
        row[0] = random.random()
        return [row]
serve(Sample)
""")
    cancel = threading.Event()
    cases = [CASES[0], CASES[-1], CASES[1]]
    first = cases[0]["physics_seed"]
    factory = policy_factory(tmp_path, cancel, script)

    def collect(output, slots, failures):
        history = {}
        workers = []

        def start(case):
            workers.append(Worker(case, history, failures))
            return workers[-1]

        pool = [Slot(start, factory, cancel) for _ in range(slots)]
        rows = evaluate(cases, RUN, output, pool, cancel)
        assert all(w.closed for w in workers)
        assert all(row["outcome"] == "success" and row["elapsed_ticks"] == 5 for row in rows)
        return history, rows

    baseline, _ = collect(tmp_path / "one", 1, {})
    out = tmp_path / "multi"
    history, rows = collect(out, 2, {first: 1})
    assert sorted(r["attempt"] for r in rows) == [1, 1, 2]
    assert history[first][0] == history[first][1][:1]
    assert {k: v[-1] for k, v in baseline.items()} == {k: v[-1] for k, v in history.items()}
    assert len(list((out / "attempts").glob("*/*.json"))) == 4
    # Simulate an interrupt after persisting the attempt but before publishing the final row.
    (out / "episodes" / (digest(cases[0]) + ".json")).unlink()
    assert collect(out, 4, {}) == ({}, rows)
    with pytest.raises(ValueError, match="Resume"):
        evaluate(cases, dict(RUN, system_id="changed"), out, [Slot(None, None, cancel)], cancel)
    with pytest.raises(ValueError, match="unique"):
        evaluate(cases * 2, RUN, out, [Slot(None, None, cancel)], cancel)
    with pytest.raises(FileExistsError):
        publish(out / "results.jsonl", "duplicate")
    assert [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()] == rows
    with pytest.raises(ValueError):
        validate_run(RUN, Suite())


def test_retry_limit_invalid_configuration_and_debug_cap(tmp_path):
    case = CASES[0]
    cancel = threading.Event()
    history = {}
    factory = policy_factory(tmp_path, cancel)
    failures = {case["physics_seed"]: 20}
    start = partial(Worker, history=history, failures=failures)
    slot = Slot(start, factory, cancel)
    row, = evaluate([case], RUN, tmp_path / "fault", [slot], cancel)
    assert row["attempt"] == 3 and row["outcome"] == "simulator_fault"
    assert row["elapsed_ticks"] == 0
    assert failures[case["physics_seed"]] == 17

    def invalid(c):
        worker = Worker(c, history, {})
        worker.descriptor["episode_steps"] = 1
        return worker

    row, = evaluate([case], RUN, tmp_path / "bad", [Slot(invalid, factory, cancel)], cancel)
    assert row["outcome"] == "invalid_config" and row["attempt"] == 1
    failures.clear()
    row, = evaluate([case], RUN, tmp_path / "cap", [slot], cancel, debug_steps=1)
    assert row["outcome"] == "debug_truncation" and row["elapsed_ticks"] == 4


def test_dead_policy_is_not_a_simulator_fault(tmp_path):
    script = tmp_path / "exit.py"
    script.write_text("raise SystemExit(7)")
    cancel = threading.Event()
    slot = Slot(None, policy_factory(tmp_path, cancel, script), cancel)
    row, = evaluate(CASES[:1], RUN, tmp_path / "dead", [slot], cancel)
    assert row["outcome"] == "policy_error" and row["attempt"] == 1


@pytest.mark.parametrize("feedback", [False, True])
def test_policy_chunks_and_future_revisions(tmp_path, feedback):
    script = tmp_path / "chunk.py"
    script.write_text(f"""from dexjoco2_common.leaderboard.service import Hold, serve
class Chunk(Hold):
    feedback = {feedback}
    def act(self, header, buffers):
        step = header['step']
        row = super().act(header, buffers)[0]
        row[0] = step
        return dict(protocol=header["protocol"], type="action", session=header["session"],
                    observation_step=step, target_step=step, revision=step, actions=[row]*3)
serve(Chunk)
""")
    case = CASES[0]
    with closing(policy_factory(tmp_path, None, script)()) as policy:
        policy.start(case)
        buffers = public_buffers(policy.reset, observation(case))
        values = [policy.action(i, buffers)[0] for i in range(4)]
        assert values == ([0, 1, 2, 3] if feedback else [0, 0, 0, 3])
        assert policy.count == (4 if feedback else 2)
        policy.end()


def test_cancel_handshake_and_reap_process(tmp_path):
    cancel = threading.Event()
    script = tmp_path / "hang.py"
    marker = tmp_path / "pid"
    script.write_text(f"import os, time\nopen({str(marker)!r}, 'w').write(str(os.getpid()))\ntime.sleep(30)")
    timer = threading.Timer(0.3, cancel.set)
    timer.start()
    start = time.monotonic()
    try:
        with pytest.raises(CancelledError):
            policy_factory(tmp_path, cancel, script)()
    finally:
        timer.join()
    assert time.monotonic() - start < 4
    with pytest.raises(ProcessLookupError):
        os.kill(int(marker.read_text()), 0)


@pytest.mark.skipif(os.getenv("DEXJOCO_TEST_BWRAP") != "1", reason="Requires unprivileged user namespaces")
def test_isolated_policy_cannot_read_private_files(tmp_path):
    secret = tmp_path / "trace.jsonl"
    secret.write_text("private")
    script = tmp_path / "policy.py"
    script.write_text(f"""from pathlib import Path
import os
from dexjoco2_common.leaderboard.service import Hold, serve
assert not Path({str(secret)!r}).exists()
assert not Path('/proc/{os.getpid()}').exists()
assert 'DEXJOCO_TEST_BWRAP' not in os.environ
serve(Hold)
""")
    with closing(policy_factory(tmp_path, None, script, isolated=True)()) as policy:
        policy.start(CASES[0])
        policy.end()


def test_lerobot_adapter_with_local_act_checkpoint(tmp_path):
    pytest.importorskip("lerobot", minversion="0.7.1")
    import torch
    from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    # This is an untrained CPU fixture. No training dataset or remote weights.
    cfg = ACTConfig(
        device="cpu", push_to_hub=False, pretrained_backbone_weights=None,
        chunk_size=2, n_action_steps=2, use_vae=False, dim_model=32, n_heads=4,
        dim_feedforward=64, n_encoder_layers=1, n_decoder_layers=1,
        input_features={
            "observation.state": PolicyFeature(FeatureType.STATE, (62,)),
            "observation.images.ego": PolicyFeature(FeatureType.VISUAL, (3, 480, 640)),
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (62,))},
        normalization_mapping={k: NormalizationMode.IDENTITY for k in ("STATE", "VISUAL", "ACTION")},
    )
    path = tmp_path / "checkpoint"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        ACTPolicy(cfg).save_pretrained(path)
    for processor in make_pre_post_processors(cfg):
        processor.save_pretrained(path)
    command = launch_command(sys.executable, None, path, trusted_local=True)
    with closing(PolicyClient(command, {}, tmp_path / "act.log", timeout=60, cancel=None)) as policy:
        for case, width in ((CASES[0], 31), (CASES[-1], 62)):
            policy.start(case)
            action = policy.action(0, public_buffers(policy.reset, observation(case)))
            assert len(action) == width
            policy.end()
