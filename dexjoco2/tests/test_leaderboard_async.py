"""Real-Time Async timing, IPC and isolated session regressions. No Isaac app required."""

from concurrent.futures import CancelledError
from contextlib import closing
from copy import deepcopy
from functools import partial
import json
import os
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from dexjoco2_common.leaderboard.bundle import PROTOCOL, digest
from dexjoco2_common.leaderboard.manifest import Suite, manifest
from dexjoco2_common.leaderboard.protocol import ASYNC, ASYNC_SETTINGS, earliest_step
from dexjoco2_common.leaderboard.scoring import validate_result
from dexjoco2_common.leaderboard.timeline import Timeline, replay
from dexjoco2_common.leaderboard.timing import timing_report
from tools.leaderboard.__main__ import select_cases
from tools.leaderboard.async_loop import AsyncLoop
from tools.leaderboard.evaluator import Slot, evaluate
from tools.leaderboard.policy import PolicyClient, launch_command
from tools.leaderboard.simulation import contract_for
from tools.leaderboard.tactile import TactileWindow

TASK = "insert_usb"
CASE = next(manifest(ASYNC, tasks=[TASK]))
RUN = dict(protocol=PROTOCOL, suite="public", mode=ASYNC, suite_sha256=CASE["suite_sha256"],
           system_id="test", delivered_hz={}, evaluation="diagnostic", isolation="trusted-local",
           async_settings=ASYNC_SETTINGS)
MS = 1_000_000


def test_irregular_trajectory_independent_of_wall_speed():
    # A response can be available well before its simulated boundary. For a fast
    # simulator it may instead be revealed at the last possible boundary.
    def simulate(wall_step_ms):
        t = Timeline(True, True)
        clock = 0
        releases = []
        actual = []
        delays = iter([80, 20, 40, 348, 1, 18, 30, 2, 30])
        for step in range(20):
            if releases and (releases[0][0] <= step or releases[0][1] <= step * wall_step_ms):
                _, _, stamp, source = releases.pop()
                clock = stamp // MS
                t.receive(stamp, None, 0, [source])
                t.complete(stamp)
            value, send = t.advance()
            actual.append(value)
            if send:
                delay = next(delays)
                start = max(clock, step * wall_step_ms)
                t.request(step, start * MS)
                releases.append((earliest_step(step, delay * MS), start + delay, (start + delay) * MS, step))
        if releases:
            _, _, stamp, source = releases.pop()
            t.receive(stamp, None, 0, [source])
            t.complete(stamp)
        trace, metrics = t.finish(max(clock + 1, 20 * wall_step_ms) * MS)
        assert replay(trace, metrics["wall_ns"]) == metrics
        assert metrics["dropped_windows"] == 3
        assert [r["step"] for r in trace["requests"]][:5] == [0, 3, 4, 6, 17]
        assert actual[:7] == [None, None, None, 0, 3, 3, 4]
        assert trace["requests"][4]["windows"] == ASYNC_SETTINGS["tactile_windows"]
        return trace["steps"], actual

    assert simulate(1) == simulate(24) == simulate(55) == simulate(200)


def test_revisions_only_replace_unexecuted_targets():
    t = Timeline(True, False)
    assert t.advance() == (None, True)
    t.request(0, 0)
    t.receive(10 * MS, 0, 0, [0, 1, 2, 3, 4, 5])
    t.receive(40 * MS, 1, 2, [11, 12, 13])
    t.receive(41 * MS, 2, 1, [22, 23])
    t.receive(42 * MS, 2, 2, [32, 33])
    t.complete(80 * MS)
    assert t.advance() == (1, False)
    assert t.advance() == (12, False)
    assert t.advance() == (13, True)
    t.request(3, 100 * MS)
    t.receive(180 * MS, None, 5, [41])
    t.complete(180 * MS)
    assert t.advance() == (4, False)
    assert t.advance() == (5, False)
    trace, m = t.finish(200 * MS)
    assert (m["expired"], m["replaced"], m["unused"], m["held_steps"]) == (2, 6, 1, 1)
    assert replay(trace, m["wall_ns"]) == m
    trace["steps"][1] = None
    with pytest.raises(ValueError):
        replay(trace, m["wall_ns"])


def test_open_loop_uses_last_covered_step_for_next_request():
    t = Timeline(False, False)
    t.advance()
    t.request(0, 0)
    t.receive(0, None, 0, [4, 5, 6])
    t.complete(0)
    assert [t.advance() for _ in range(3)] == [(4, False), (5, False), (6, True)]


class Worker:
    def __init__(self, case, actions, fail_once=None):
        contract = contract_for(TASK)
        self.actions, self.fail_once = actions, fail_once
        self.descriptor = dict(
            effective=dict(suite_sha256=case["suite_sha256"], fixture_sha256=case["fixture_sha256"],
                           initialization="task-default", signature=contract["signature"], physics_hz=120,
                           tactile_hz={}, cameras=case["cameras"], sides=contract["sides"],
                           tactile_method="tacmap_li", visual_seed=case["visual_seed"]),
            fps=30, action_dim=31, task_description=contract["instruction"], episode_steps=case["limit_ticks"] // 4)
        self.obs = dict(agent_pos=np.asarray([0.] * 25 + [1., 0., 0., 0., 1., 0.], np.float32),
                        pixels={k: np.zeros((480, 640, 3), np.uint8) for k in case["cameras"]})

    def reset(self, *, seed):
        self.index = 0
        return self.obs, dict(seed=seed, steps=self.descriptor["episode_steps"], recipe_sha256=digest(seed),
                              judgement_sha256=digest("target"))

    def step(self, action):
        if self.fail_once:
            from tools.training.common.sim.seed_trace import SimulatorFault
            self.fail_once.pop()
            raise SimulatorFault("interrupted in flight")
        self.actions.append(action)
        self.index += 1
        done = self.index == 6
        return self.obs, 0, done, False, dict(is_success=done, metrics=dict(executed_physics_steps=2 if done else 4))

    def close(self):
        pass


def client(tmp_path, body, *, rates=None, timeout=4, cancel=None, isolated=False, deform=None):
    script = tmp_path / "backend.py"
    script.write_text("""import time
from dexjoco2_common.leaderboard.service import Hold, serve
class Policy(Hold):
    def configure(self, hello):
        assert hello['mode'] == 'real_time_async'
    def act(self, header, buffers):
        act = super().act(header, buffers)
""" + "".join(f"        {line}\n" for line in body.splitlines()) + "serve(Policy)\n")
    cmd = launch_command(sys.executable, script, None, trusted_local=not isolated)
    return partial(PolicyClient, cmd, rates or {}, tmp_path / "policy.log", timeout=timeout,
                   cancel=cancel, mode=ASYNC, deform=deform)


def test_async_evaluation_retry_resume_and_trace(tmp_path):
    actions = []
    cancel = threading.Event()
    factory = client(tmp_path, "time.sleep(.04)\nreturn act", cancel=cancel)
    slot = Slot(partial(Worker, actions=actions, fail_once=[1]), factory, cancel)
    out = tmp_path / "run"
    row, = evaluate([CASE], RUN, out, [slot], cancel)
    assert row["attempt"] == 2 and row["outcome"] == "success" and row["first_success_tick"] == 22
    assert actions[:2] == [None, None] and len(actions) == 6
    t = row["timing"]
    assert t["held_steps"] >= 4 and min(t["latency_ns"]) >= 40 * MS
    assert timing_report([row])["rtf"] == 22 * 1e9 / (120 * t["wall_ns"])
    assert evaluate([CASE], RUN, out, [slot], cancel) == [row] and len(actions) == 6
    with pytest.raises(ValueError):
        evaluate([CASE], dict(RUN, mode="sync"), out, [slot], cancel)
    for k in ("wall_ns", "held_steps", "age_steps", "offered", "unused", "dropped_windows"):
        bad = deepcopy(row)
        bad["timing"][k] = -1
        with pytest.raises(ValueError):
            validate_result(bad, CASE, digest(RUN))
    impossible = dict(t, latency_ns=[200 * MS, 20 * MS], offered=2, held_steps=6,
                      age_steps=0, unused=2, wall_ns=300 * MS)
    with pytest.raises(ValueError, match="one Async channel"):
        validate_result(dict(row, timing=impossible, inference_count=2, inference_ns=220 * MS), CASE, digest(RUN))
    path = next((out / "attempts").glob("*/2.json"))
    record = json.loads(path.read_text())
    record["timeline"]["steps"][0] = [0, 0, 0]
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        evaluate([CASE], RUN, out, [slot], cancel)


def test_streamed_action_ready_before_final_reply(tmp_path):
    actor = client(tmp_path, """yield act
time.sleep(.09)
yield dict(protocol=header['protocol'], type='action', session=header['session'],
           observation_step=header['step'], target_step=header['step']+1, revision=2, actions=act*5)""")
    with closing(actor()) as policy:
        policy.start(CASE)
        obs = Worker(CASE, []).obs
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


@pytest.mark.parametrize("body", [
    "return dict(type='action', session='stale')", "return []",
    "time.sleep(2)\nreturn act", "yield act\ntime.sleep(2)\nyield act",
])
def test_policy_fault_does_not_score_or_retry(tmp_path, body):
    cancel = threading.Event()
    policy = client(tmp_path, body, timeout=.5, cancel=cancel)
    slot = Slot(partial(Worker, actions=[]), policy, cancel)
    row, = evaluate([CASE], RUN, tmp_path / "run", [slot], cancel)
    assert row["outcome"] == "policy_error" and row["attempt"] == 1 and row["timing"] is None


def test_cancel_in_flight(tmp_path):
    cancel = threading.Event()
    with closing(client(tmp_path, "time.sleep(10)\nreturn act", cancel=cancel)()) as policy:
        policy.start(CASE)
        with closing(AsyncLoop(policy, time.monotonic_ns())) as loop:
            loop.action(0, Worker(CASE, []).obs)
            cancel.set()
            with pytest.raises(CancelledError):
                loop.finish(1)


@pytest.mark.parametrize("compressed", [False, True])
def test_retain_tactile_windows_while_busy(tmp_path, compressed):
    rates = {"finger_wrench": 120, "deform_map": 60}
    fmt = dict(encoding="mm", compression="lz4" if compressed else "none")
    factory = client(tmp_path, """import struct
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
        policy.start(CASE)
        obs = Worker(CASE, []).obs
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


def test_async_partition_same_physical_cases():
    for shard in range(3):
        args = ([TASK, "cabinet_retrieval"], "paired", 10, shard, 3)
        sync = select_cases(*args)
        delayed = select_cases(*args, mode=ASYNC)
        assert sync and all(c["mode"] == ASYNC for c in delayed)
        assert [(r["pair_id"], r["physics_seed"], r["visual_seed"]) for r in delayed] == [
            (r["pair_id"], r["physics_seed"], r["visual_seed"]) for r in sync]
        assert not {r["episode_id"] for r in sync}.intersection(r["episode_id"] for r in delayed)


@pytest.mark.skipif(os.getenv("DEXJOCO_TEST_BWRAP") != "1", reason="Requires unprivileged user namespaces")
def test_private_cases_and_resume_are_separate(tmp_path):
    suite = Suite((123, 456, 789))
    cases = select_cases([TASK], "standard", 1, 0, 1, suite=suite, mode=ASYNC)
    assert len(cases) == 1 and cases[0]["seed"] == 123
    assert cases[0]["physics_seed"] != CASE["physics_seed"]
    cancel = threading.Event()
    actions = []
    factory = client(tmp_path, "return act", cancel=cancel, isolated=True)
    slot = Slot(partial(Worker, actions=actions), factory, cancel)
    run = dict(RUN, suite=suite.name, isolation="bubblewrap")
    out = tmp_path / "private"
    rows = evaluate(cases, run, out, [slot], cancel, suite=suite)
    assert rows[0]["outcome"] == "success" and len(actions) == 6
    assert evaluate(cases, run, out, [slot], cancel, suite=suite) == rows and len(actions) == 6
    with pytest.raises(ValueError):
        evaluate(cases, run, out, [slot], cancel)
    with pytest.raises(ValueError):
        evaluate([CASE], RUN, out, [slot], cancel)


@pytest.mark.skipif(os.environ.get("DEXJOCO_TEST_BWRAP") != "1", reason="Requires unprivileged user namespaces")
def test_isolated_policy_group_stops_between_requests(tmp_path):
    actor = client(tmp_path, """import threading,sys
def background():
    while True:
        print("tick", file=sys.stderr, flush=True)
        time.sleep(.005)
threading.Thread(target=background, daemon=True).start()
time.sleep(.025)
return act""", isolated=True)
    with closing(actor()) as policy:
        policy.start(CASE)
        start = time.monotonic_ns()
        with closing(AsyncLoop(policy, start)) as loop:
            loop.action(0, Worker(CASE, []).obs)
            loop.finish(time.monotonic_ns() - start)
        time.sleep(.03)
        before = (tmp_path / "policy.log").read_text()
        time.sleep(.1)
        assert "tick" in before and (tmp_path / "policy.log").read_text() == before
        policy.end()
