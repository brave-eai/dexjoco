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
from dexjoco2_common.tacmap_image import TACMAP_ENCODING, tacmap_image
from tools.leaderboard.evaluator import Slot, evaluate, publish, report, result
from tools.leaderboard.__main__ import select_cases
from tools.leaderboard.tactile import TactileWindow
from tools.leaderboard.replay_wrench import compare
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
           system_id="test", delivered_hz={}, evaluation="diagnostic", isolation="trusted-local")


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

    initial = window.boundary(0, 0., fields(0))
    valid = [False] * (map_hz // 30 - 1) + [True]
    assert observation_header(reset, 0)["sample_valid"]["deform_map"] == valid
    assert initial["deform_map_fresh"][:, 0, 0].tolist() == valid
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
    from dexjoco2_common.leaderboard.protocol import validate_payload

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
    script = tmp_path / "verify.py"
    script.write_text(f"""import hashlib
from dexjoco2_common.leaderboard.service import Hold, serve
class Verify(Hold):
    def configure(self, hello):
        assert hello['deform_format'] == {fmt!r}
    def reset(self, message):
        assert message.get('deform_format') == {fmt!r}
        super().reset(message)
    def act(self, header, buffers):
        assert hashlib.sha256(buffers['deform_map']).hexdigest() == {expected!r}
        return super().act(header, buffers)
serve(Verify)
""")
    obs = observation(case)

    def sample(tick):
        return dict(tactile=mm[tick * hz // 120 - 1], contact_sim_time=tick / 120,
                    tactile_sim_time=tick / 120, contact_report_fresh=np.ones((1, 5), bool))

    initial = window.boundary(0, 0, sample(0))
    if not compressed:
        assert not initial["deform_map"][:-1].any()
        np.testing.assert_array_equal(initial["deform_map"][-1], reference[-1])
    for t in (1, 2, 3):
        window.substep(t, SimpleNamespace(read=lambda: sample(t)))
    obs.update(window.boundary(4, 4 / 120, sample(4)))
    command = launch_command(sys.executable, script, None, trusted_local=True)
    with closing(PolicyClient(command, rates, tmp_path / "verify.log", timeout=10,
                              cancel=None, deform=fmt)) as policy:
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
    run = dict(RUN, evaluation="full", agent="test", policy_scope="single_frozen", external_data=[],
               delivered_hz=rates, used_hz=rates, **window.format)
    validate_run(run, Suite())
    for invalid in (dict(encoding=encoding, compression="jpeg"), dict(encoding="int8", compression="lz4")):
        with pytest.raises(ValueError):
            validate_run(dict(run, deform_format=invalid), Suite())
        with pytest.raises(ValueError):
            TactileWindow(rates, ["right"], deform=invalid)


@pytest.mark.parametrize("flags,hz,encoding", [
    ([], 30, TACMAP_ENCODING), (["tacmap"], 30, TACMAP_ENCODING), (["mm"], 30, "mm"),
    (["60"], 60, TACMAP_ENCODING), (["120", "--compress-deform"], 120, TACMAP_ENCODING),
    (["120", "--deform-format", "mm", "--compress-deform"], 120, "mm"),
])
def test_deform_cli_configures_each_sim_device(monkeypatch, tmp_path, flags, hz, encoding):
    from tools.leaderboard import __main__ as cli

    def capture(cases, run, output, slots, cancel, *, debug_steps):
        assert run["delivered_hz"] == run["used_hz"] == {"deform_map": hz}
        fmt = {"encoding": encoding, "compression": "lz4" if "--compress-deform" in flags else "none"}
        assert run.get("deform_format") == fmt
        assert [s.worker_factory.keywords["device"] for s in slots] == ["cuda:0", "cuda:1"]
        for slot in slots:
            assert slot.worker_factory.keywords["rates"] == slot.policy_factory.args[1] == run["delivered_hz"]
            assert slot.worker_factory.keywords["deform"] == slot.policy_factory.keywords["deform"] == fmt
        return []

    monkeypatch.setattr(cli, "evaluate", capture)
    monkeypatch.setattr(cli.signal, "signal", lambda *_: None)
    monkeypatch.setattr(sys, "argv", ["leaderboard", "--trusted-local", "--task", USB, "--output", str(tmp_path),
                                     "--sim-devices", "cuda:0,cuda:1", "--policy-script", __file__,
                                     "--deform-map", *flags, "--used-deform-map", str(hz)])
    cli.main()


@pytest.mark.parametrize("flags", [
    ["--deform-format", "mm"], ["--compress-deform"],
    ["--deform-map", "mm", "--deform-format", "tacmap"],
    ["--deform-map", "tacmap", "--deform-format", "mm"],
])
def test_reject_inconsistent_map_options(flags):
    import argparse
    from tools.leaderboard.options import add_deform_arguments, deform_settings

    parser = argparse.ArgumentParser()
    add_deform_arguments(parser)
    with pytest.raises(SystemExit) as exc:
        deform_settings(parser, parser.parse_args(flags))
    assert exc.value.code == 2


def test_reject_policy_map_format_different_from_run(tmp_path):
    cancel = threading.Event()
    rates = {"deform_map": 60}
    cmd = launch_command(sys.executable, None, None, trusted_local=True)
    policy = partial(PolicyClient, cmd, rates, tmp_path / "policy.log", timeout=5, cancel=cancel)
    run = dict(RUN, delivered_hz=rates, deform_format=dict(encoding="mm", compression="none"))
    slot = Slot(lambda case: pytest.fail("Worker should not start"), policy, cancel)
    row, = evaluate(CASES[:1], run, tmp_path / "mismatch", [slot], cancel)
    assert row["outcome"] == "invalid_config" and row["elapsed_ticks"] == 0


def test_private_seed_file_must_be_hidden(tmp_path):
    from tools.leaderboard.__main__ import main
    project = tmp_path / "model"
    project.mkdir()
    seeds = project / "seeds.json"
    seeds.write_text("[11,12,13]")
    options = ["--private-seeds", str(seeds), "--output", str(tmp_path / "out")]
    for args in (["--policy-dir", str(project)], ["--trusted-local"], ["--trusted-local", "--full", "--agent", "x"]):
        with pytest.raises(SystemExit) as exc:
            main([*options, *args])
        assert exc.value.code == 2


@pytest.mark.parametrize("mode", ["sync", "real_time_async"])
def test_community_full_requires_explicit_opt_out(tmp_path, monkeypatch, capsys, mode):
    from tools.leaderboard import __main__ as cli, options
    from tools.leaderboard.preflight import main as check_policy

    def capture(cases, run, output, slots, cancel, **kwargs):
        assert len(cases) == 2700 and run["mode"] == mode
        assert run["evaluation"] == "full" and run["isolation"] == "trusted-local"
        assert slots[0].policy_factory.args[0][0][0] != "bwrap"
        validate_run(run, Suite())
        return []

    monkeypatch.setattr(options, "has_bubblewrap", lambda: False)
    monkeypatch.setattr(cli, "environment", lambda *args: {"cpu": "test"})
    monkeypatch.setattr(cli, "evaluate", capture)
    monkeypatch.setattr(cli.signal, "signal", lambda *_: None)
    flags = ["--mode", mode, "--full", "--agent", "test", "--output", str(tmp_path / "out")]
    for command, args in ((check_policy, []), (cli.main, flags)):
        with pytest.raises(SystemExit):
            command(args)
        assert "--trusted-local" in capsys.readouterr().err
        command([*args, "--trusted-local"])
        output = capsys.readouterr()
        assert "without a sandbox" in output.err
        assert json.loads(output.out)["isolation"] == "trusted-local"


def test_reject_unisolated_private_evaluation_and_mismatched_launcher(tmp_path):
    private = Suite((11, 12, 13))
    cancel = threading.Event()
    with pytest.raises(ValueError, match="requires Bubblewrap"):
        evaluate([next(manifest("sync", suite=private))], dict(RUN, suite=private.name),
                 tmp_path / "private", [None], cancel, suite=private)
    slot = Slot(lambda case: pytest.fail("Unexpected worker start"), policy_factory(tmp_path, cancel), cancel)
    row, = evaluate(CASES[:1], dict(RUN, isolation="bubblewrap"), tmp_path / "wrong", [slot], cancel)
    assert row["outcome"] == "invalid_config" and not row["elapsed_ticks"]


def test_pairs_and_shards_cover_all_tasks():
    tasks = sorted({c["task"] for c in manifest("sync")})
    parts = [select_cases(tasks, "paired", 75, i, 3) for i in range(3)]
    assert sum(map(len, parts)) == len({c["episode_id"] for part in parts for c in part}) == 2700
    for part in parts:
        assert len({c["pair_id"] for c in part}) * 2 == len(part)
    subset = select_cases(tasks, "paired", 1, 0, 1)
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


def test_full_report_requires_all_shards_and_no_errors():
    run = dict(RUN, evaluation="full", agent="test", policy_scope="single_frozen", external_data=[], used_hz={})
    table = {case["episode_id"]: case for case in manifest("sync")}
    run_hash = digest(run)
    rows = [result(c, run_hash, 1, "success" if c["condition"] == "standard" else "timeout",
                   c["limit_ticks"], 2, 200) for shard in (1, 0) for c in manifest("sync", shard=shard, shards=2)]
    summary = report(run, rows, table)
    assert summary["score"]["mean"] == 0.5 and summary["score"]["std"] == 0
    assert summary["resolved"] == 2700 and summary["inference_count"] == 5400
    assert report(run, rows[:-2], table)["score"] is None
    rows[-1].update(outcome="simulator_fault", first_success_tick=None)
    partial = report(run, rows, table)
    assert partial["score"] is None and partial["resolved"] == 2699


def test_full_run_rejects_debug_cap_missing_pair_or_unsupported_rate(tmp_path):
    run = dict(RUN, evaluation="full", agent="test", policy_scope="single_frozen", external_data=[], used_hz={})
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
    rows = evaluate(cases, RUN, out, [slot], cancel)
    attempts = history[cases[0]["physics_seed"]]
    assert list(map(len, attempts)) == [2, 0 if drift else 2]
    report = json.loads((out / "report.json").read_text())
    assert report["resolved"] == (1 if drift else 2)
    assert report["score"] is None
    assert report["by_condition"]["randomized"] == {"invalid_config" if drift else "success": 1}
    assert evaluate(cases, RUN, out, [slot], cancel) == rows
    assert len(attempts) == 2
    next((out / "pairs").glob("*.json")).write_text("{}")
    with pytest.raises(ValueError, match="Pair settings"):
        evaluate(cases, RUN, out, [slot], cancel)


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
