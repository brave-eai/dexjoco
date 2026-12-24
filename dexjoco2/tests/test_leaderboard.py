"""Offline conformance, timing replay and submissions. No simulator or training dependencies."""

from collections import Counter
from copy import deepcopy
import json
import math
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pytest

from tools.dexjoco2_common.leaderboard.__main__ import example, verify_timing
from tools.dexjoco2_common.leaderboard.bundle import HZ, canonical, digest, load_catalog, load_fixtures, parse, time_limit
from tools.dexjoco2_common.leaderboard.freeze import success_ticks
from tools.dexjoco2_common.leaderboard.manifest import PUBLIC, Suite, manifest, validate_manifest
from tools.dexjoco2_common.leaderboard.protocol import (
    ASYNC, ASYNC_SETTINGS, earliest_step, end_message, observation_header, reset_message, sample_ticks,
    tactile_rates, validate_action, validate_observation, wire_blocks,
)
from tools.dexjoco2_common.leaderboard.scoring import ERRORS, score, validate_result, validate_run
from tools.dexjoco2_common.leaderboard.submission import LIMITS, export, validate
from tools.dexjoco2_common.leaderboard.timeline import Timeline, replay
from tools.dexjoco2_common.leaderboard.trajectories import TASKS, block_size, decode, pack

MS = 1_000_000
METADATA = dict(team="Bench", access="open", code="https://example.org/code")


@pytest.fixture(scope="module")
def cases():
    return list(manifest("sync"))


def test_offline_bundle_and_all_human_limits():
    catalog, _ = load_catalog()
    fixtures = load_fixtures(catalog)
    limits = [38, 16, 16, 34, 15, 39, 10, 48, 18, 48, 29, 27, 38, 33, 35, 32, 16, 20]
    tasks = catalog["tasks"]
    assert len(tasks) == len(fixtures) == 18
    assert [tasks[t]["limit_s"] for t in sorted(tasks)] == limits
    assert sum(limits) * 150 == 76_800
    assert sum(len(task["human_ticks"]) for task in tasks.values()) == 1800
    for name, task in tasks.items():
        ticks = task["human_ticks"]
        assert all(0 < n <= task["limit_s"] * HZ for n in ticks)
        assert task["limit_s"] == math.ceil(max(1.5 * sum(ticks) / 100, max(ticks)) / HZ)
        meta = fixtures[name]["metadata"]
        assert meta["episode_id"] == task["fixture_id"] and meta["task_name"] == name
        assert "initial_object_poses" not in meta and "reset_recipe" not in meta
        assert meta["operation_mode"] == task["operation_mode"]
        assert meta["camera_configuration"]["resolution"] == [640, 480]
        assert ("retrieval_region" in meta) == (name == "cabinet_retrieval")
        if task["operation_mode"] == "single_right":
            assert task["cameras"] == ["ego", "wrist_right"]
    assert tasks["cabinet_retrieval"]["cameras"] == ["ego"]


def test_success_clock_and_integer_ceiling():
    meta = dict(episode_id="demo", success=True, end_reason="success", physics_hz=120, success_sim_time=2.5)
    for tail in (0.17, 1, 3.83):
        assert success_ticks(meta, 0.5, 2.5 + tail) == 240
    for override in (dict(success=False), dict(physics_hz=60), dict(success_sim_time=2.504),
                     dict(success_sim_time=0.1), dict(success_sim_time=4)):
        with pytest.raises(ValueError):
            success_ticks(dict(meta, **override), 0.5, 3)
    assert time_limit([80] * 100) == 1
    assert time_limit([80] * 99 + [81]) == 2
    assert time_limit([1] * 99 + [121]) == 2
    for invalid in ([], [False], [-1], [1.5]):
        with pytest.raises(ValueError):
            time_limit(invalid)


def test_pinned_cases_and_instructions(cases):
    assert PUBLIC == (2741, 5189, 9323)
    assert len({row["physics_seed"] for row in cases}) == 1350
    assert digest(cases) == "a16b04f60abebd9f01b9a0137e4a880c29b1f099c9e1167bc02bce5f490dcddb"
    assert digest(list(manifest(ASYNC))) == "d27ce0ae3d681ceeb2ecc22b1f02e16a3bbe0854c900f41f6b8b1332e5c3c7d9"
    tasks = load_catalog()[0]["tasks"]
    for standard, randomized in zip(cases[::2], cases[1::2], strict=True):
        task = tasks[standard["task"]]
        assert standard["instruction_id"] == 0 and standard["instruction"] == task["instruction"]
        assert standard["visual_seed"] is standard["language_seed"] is None
        assert randomized["instruction"] == task["variants"][randomized["instruction_id"] - 1]
        assert len({randomized[k + "_seed"] for k in ("physics", "visual", "language", "policy")}) == 4
    for name, tokens in {"safe_unlocking": ("12", "confirm", "clockwise"),
                         "unlock_phone": ("123",), "childproof_bottle": ("counterclockwise",),
                         "cabinet_retrieval": ("corn", "apple"), "hanoi": ("medium", "small", "large")}.items():
        assert all(all(t in text.lower() for t in tokens) for text in tasks[name]["variants"])


@pytest.mark.parametrize("tier,pairs", [("quick", 10), ("core", 25)])
def test_first_seed_tiers(cases, tier, pairs):
    selected = list(manifest("sync", tier=tier))
    assert selected == [c for c in cases if c["seed"] == PUBLIC[0] and c["pair_index"] < pairs]
    for task in load_catalog()[0]["tasks"]:
        variants = Counter(c["instruction_id"] for c in selected if c["task"] == task and c["condition"] == "randomized")
        assert sorted(variants.values()) == ([1] * 10 if tier == "quick" else [2] * 5 + [3] * 5)
    run = example(tier=tier)["run"]
    run.update(used_hz={}, api_model="example/planner-2026")
    with pytest.raises(ValueError, match="Tactile delivery"):
        score(run, [])
    run["delivered_hz"] = {}
    del run["deform_format"]
    report = score(run, results(selected, run, lambda c: c["condition"] == "standard"))
    assert report["results"]["episodes"] == 36 * pairs and report["results"]["std"] is None
    assert report["view"] == report["input"] == "vision"
    with pytest.raises(ValueError, match="exceeds"):
        validate_run(dict(run, used_hz={"finger_wrench": 30}), Suite())
    assert report["breakdown"]["by_seed"]["2741"]["mean"] == 0.5 and report["eligible"] == (tier == "core")
    with pytest.raises(ValueError, match="Missing"):
        score(run, results(selected[:-2], run, lambda _: True))


def test_manifest_subsets(cases):
    subset = ["insert_usb", "cabinet_retrieval"]
    assert {r["episode_id"]: r for r in manifest("sync", tasks=subset)} == {
        r["episode_id"]: r for r in cases if r["task"] in subset}
    for kwargs in (dict(tasks=[]), dict(tasks=["unknown"]), dict(tasks=subset * 2), dict(shard=1)):
        with pytest.raises(ValueError):
            list(manifest("sync", **kwargs))


def test_private_separation_and_case_integrity(cases):
    for seeds in ((1, 2), (1, 1, 2), (1, PUBLIC[1], 3), (1, 2, True), (1, 2, 2**32)):
        with pytest.raises(ValueError):
            Suite(seeds)
    private = Suite((10, 20, 30))
    rows = list(manifest("sync", suite=private))
    validate_manifest(rows, "sync", suite=private)
    assert rows[0]["physics_seed"] != cases[0]["physics_seed"]
    with pytest.raises(ValueError):
        validate_manifest(rows, "sync")
    for override in (dict(protocol="unknown"), dict(physics_seed=0), dict(pair_index=False), dict(cameras=["ego"])):
        with pytest.raises(ValueError, match="Modified case"):
            validate_manifest([dict(cases[0], **override), *cases[1:]], "sync")


def results(cases, run, succeeds):
    run_hash = digest(run)
    extra = {"timing": dict(latency_ns=[80 * MS] * 10)}
    if run["mode"] == ASYNC:
        # Ten 80 ms single-target inferences in 30 steps. The last target arrives too late.
        extra["timing"] = dict(wall_ns=2_000_000_000, trace_sha256="f" * 64, latency_ns=[80 * MS] * 10,
                               held_steps=21, age_steps=27, offered=10, expired=0, blended=0,
                               replaced=0, unused=1, dropped_windows=0)
    for case in cases:
        ok = succeeds(case)
        yield dict(protocol=case["protocol"], episode_id=case["episode_id"], case_sha256=digest(case),
                   run_sha256=run_hash, attempt=1, outcome="success" if ok else "failure",
                   termination_reason="task_success" if ok else "task_failure",
                   elapsed_ticks=120, first_success_tick=120 if ok else None,
                   inference_count=10, inference_ns=800_000_000, **extra)


@pytest.mark.parametrize("ok", [True, False])
def test_extremes(cases, ok):
    run = example()["run"]
    report = score(run, results(cases, run, lambda _: ok))
    assert report["eligible"] and report["results"]["episodes"] == 2700
    assert report["results"]["mean"] == float(ok) and report["results"]["std"] == 0
    assert report["performance"]["mean_success_s"] == (1 if ok else None)
    assert report["performance"]["latency_ms"] == dict(mean=80, p50=80, p95=80, p99=80)


def test_weighting_and_sample_std(cases):
    run = example()["run"]
    rows = results(cases, run, lambda case: case["seed"] == PUBLIC[2] or
                   (case["seed"] == PUBLIC[1] and case["condition"] == "standard"))
    report = score(run, reversed(list(rows)))
    assert [v["mean"] for v in report["breakdown"]["by_seed"].values()] == [0, 0.5, 1]
    assert report["results"]["mean"] == report["results"]["std"] == 0.5
    assert {k: v["mean"] for k, v in report["breakdown"]["by_condition"].items()} == {"standard": 2 / 3, "randomized": 1 / 3}
    assert {k: v["mean"] for k, v in report["breakdown"]["by_arm"].items()} == {"bimanual": 0.5, "single_right": 0.5}
    assert all(row["mean"] == 0.5 for row in report["breakdown"]["by_task"].values())
    run["policy_scope"] = "task_specific"
    report = score(run, results(cases, run, lambda case: case["task"] == "insert_usb"))
    assert report["results"]["mean"] == 1 / 18 and not report["eligible"]


def test_async_requires_policy_reuse_and_fixed_schedule():
    run = example(ASYNC)["run"]
    assert run["async_settings"]["reset"] == "reuse_process"
    validate_run(run, Suite())
    for override in (dict(reset="none"), dict(replan_ratio=.5)):
        with pytest.raises(ValueError, match="Async scheduling"):
            validate_run(dict(run, async_settings=dict(ASYNC_SETTINGS, **override)), Suite())


def test_incomplete_or_mixed_results_never_score(cases):
    run = example()["run"]
    rows = list(results(cases, run, lambda _: False))
    with pytest.raises(ValueError, match="Missing 1 episodes"):
        score(run, rows[:-1])
    for more in (rows[:1], [dict(rows[0], episode_id="extra")]):
        with pytest.raises(ValueError, match="Unexpected or duplicate"):
            score(run, rows + more)
    for override in [dict(protocol="wrong"), dict(attempt=False), dict(attempt=4), dict(case_sha256="fake"),
                     dict(run_sha256="fake"), dict(inference_ns=math.nan), dict(score=1),
                     dict(timing=dict(latency_ns=[1] * 10)), dict(outcome="success"),
                     *(dict(outcome=None, termination_reason=reason, timing=None) for reason in ERRORS)]:
        with pytest.raises(ValueError):
            score(run, [dict(rows[0], **override), *rows[1:]])
    with pytest.raises(ValueError, match="Unexpected or duplicate"):
        score(dict(run, mode=ASYNC, async_settings=ASYNC_SETTINGS), rows)
    with pytest.raises(ValueError, match="mismatched"):
        score(dict(run, system_id="different"), rows)
    with pytest.raises(ValueError, match="mismatched"):
        score(dict(run, deform_format=dict(encoding="mm", compression="none")), rows)
    missing = dict(run)
    del missing["deform_format"]
    with pytest.raises(ValueError, match="format"):
        validate_run(missing, Suite())
    for override in (dict(evaluation="smoke_test"), dict(suite="private"), dict(system_id=""),
                     dict(model_name=" "), dict(method_type="unknown"), dict(model_version="1\n"),
                     dict(external_data=[" "]), dict(delivered_hz={}), dict(used_hz={"deform_map": 60})):
        with pytest.raises(ValueError):
            validate_run(dict(run, **override), Suite())


def test_last_success_tick_and_step_limit(cases):
    case = cases[0]
    run = example()["run"]
    row = next(results(cases, run, lambda _: False))
    end = case["limit_ticks"]
    validate_result(dict(row, termination_reason="max_steps", elapsed_ticks=end), case, digest(run))
    win = dict(row, outcome="success", termination_reason="task_success", elapsed_ticks=end, first_success_tick=end)
    validate_result(win, case, digest(run))
    for bad in (dict(row, termination_reason="max_steps"), dict(row, first_success_tick=1),
                dict(win, first_success_tick=end - 1), dict(win, first_success_tick=end + 1, elapsed_ticks=end + 1)):
        with pytest.raises(ValueError):
            validate_result(bad, case, digest(run))


def test_policy_boundary_and_tactile_history():
    assert tactile_rates() == {"finger_wrench": 30, "deform_map": 30}
    assert sample_ticks(0, 120) == [None, None, None, 0]
    assert sample_ticks(1, 120) == [1, 2, 3, 4]
    assert sample_ticks(2, 60) == [6, 8]
    assert sample_ticks(2, 30) == [8]
    case = next(manifest("sync", tasks=["cabinet_retrieval"]))
    reset = reset_message(case, "opaque", tactile_rates(120, 30))
    assert set(reset) == {"type", "protocol", "session", "instruction", "mode", "sides", "policy_seed",
                          "cameras", "tactile_hz", "deform_format"}
    assert reset["deform_format"] == {"encoding": "tacmap_uint8_v1", "compression": "none"}
    assert reset["sides"] == ["right", "left"] and reset["cameras"] == ["ego"]
    header = observation_header(reset, 1)
    shapes = {b["name"]: b["shape"] for b in header["buffers"]}
    spec = next(b for b in header["buffers"] if b["name"] == "deform_map")
    assert (spec["dtype"], spec["unit"], spec["wire_compression"]) == ("u1", "gray_level", "none")
    assert shapes["finger_wrench"] == [4, 2, 5, 6] and shapes["deform_map"] == [1, 2, 5, 240, 240]
    data = [bytes(math.prod(b["shape"]) * (4 if b["dtype"] == "<f4" else 1)) for b in header["buffers"]]
    validate_observation(reset, header, data)
    for bad in (dict(header, task=case["task"]), dict(header, session="past"), dict(header, physics_tick=3)):
        with pytest.raises(ValueError):
            validate_observation(reset, bad, data)
    with pytest.raises(ValueError):
        validate_observation(reset, header, [b"", *data[1:]])
    for rates in ({"deform_map": 90}, {"deform_map": 240}, {"finger_wrench": 90}, {"task": 30},
                  {"finger_wrench": 30.0}):
        with pytest.raises(ValueError):
            reset_message(case, "opaque", rates)
    assert end_message(reset)["session"] == "opaque"


@pytest.mark.parametrize("wrench", [None, 30, 60, 120])
@pytest.mark.parametrize("deform", [None, 30, 60, 120])
def test_async_sensor_combinations(wrench, deform):
    case = next(manifest(ASYNC, tasks=["cabinet_retrieval"]))
    rates = tactile_rates(wrench, deform)
    reset = reset_message(case, "test", rates)
    windows = ASYNC_SETTINGS["tactile_windows"] if rates else 1
    header = observation_header(reset, 10, windows=windows)
    assert header["sample_ticks"].keys() == rates.keys()
    for spec in header["buffers"]:
        sensor = spec["name"].removesuffix("_fresh")
        blocks = list(wire_blocks(spec))
        if sensor not in rates:
            assert blocks == [spec]
            continue
        hz = rates[sensor]
        assert header["sample_ticks"][sensor] == list(range(40 - windows * 4 + 120 // hz, 41, 120 // hz))
        assert spec["shape"][0] == windows * hz // 30
        assert [b["shape"][0] for b in blocks] == [hz // 30] * windows
    with pytest.raises(ValueError):
        observation_header(reset, 10, windows=windows + 1)


def test_actions_and_example():
    ex = example()
    case = next(manifest("sync", tasks=["insert_usb"]))
    validate_result(ex["result"], case, digest(ex["run"]))
    reset, action = ex["reset"], ex["action"]
    validate_action(reset, action, 0)
    validate_action(reset, dict(action, actions=action["actions"] * 4, revision=1, target_step=4), 0)
    for bad in (dict(action, session="old"), dict(action, observation_step=2), dict(action, actions=[]),
                dict(action, actions=[[0] * 31]), dict(action, actions=[[0] * 62]), dict(action, protocol="unknown")):
        with pytest.raises(ValueError):
            validate_action(reset, bad, 0)
    for n in (math.inf, math.nan, False, 1e40):
        bad = deepcopy(action)
        bad["actions"][0][0] = n
        with pytest.raises(ValueError):
            validate_action(reset, bad, 0)


def test_delay_probe_at_integer_boundaries():
    for ns, delay in [(0, 1), (20_000_000, 1), (33_333_333, 1), (33_333_334, 2), (40_000_000, 2),
                      (80_000_000, 3), (100_000_000, 3), (100_000_001, 4)]:
        assert earliest_step(8, ns) == 8 + delay
    assert earliest_step(0, 20_000_000, queued_ns=60_000_000) == 3
    for bad in (-1, 1.1, True):
        with pytest.raises(ValueError):
            earliest_step(0, bad)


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


@pytest.mark.parametrize("feedback", [False, True])
@pytest.mark.parametrize("horizon,second", [(30, 7), (50, 11), (7, 2)])
def test_async_replans_below_remaining_threshold(horizon, second, feedback):
    t = Timeline(feedback, False)
    for step in range(second + 1):
        action, send = t.advance()
        assert action == (step if step else None)
        assert send == (step in (0, second))
        if send:
            stamp = step * 40 * MS
            t.request(step, stamp)
            t.receive(stamp + 10 * MS, None, 0, range(horizon))
            t.complete(stamp + 10 * MS)
    trace, metrics = t.finish(1000 * MS)
    assert metrics["expired"] == 1
    assert replay(trace, metrics["wall_ns"]) == metrics


def test_async_slow_chunks_expire_and_single_targets_remain_usable():
    t = Timeline(False, False)
    assert t.advance() == (None, True)
    t.request(0, 0)
    t.receive(80 * MS, None, 0, [1, 2, 3])
    t.complete(80 * MS)
    assert [t.advance() for _ in range(3)] == [(None, False), (None, False), (None, True)]
    t.request(3, 100 * MS)
    t.receive(140 * MS, None, 0, [5])
    t.complete(140 * MS)
    assert t.advance() == (None, False)
    assert t.advance() == (5, True)
    t.request(5, 170 * MS)
    t.receive(180 * MS, None, 0, [6])
    t.complete(180 * MS)
    trace, metrics = t.finish(180 * MS)
    assert (metrics["expired"], metrics["held_steps"], metrics["unused"]) == (3, 5, 1)
    assert replay(trace, metrics["wall_ns"]) == metrics


def test_async_shorter_streamed_plan_controls_next_request():
    t = Timeline(True, False, blend=lambda a, b: [(x + y) / 2 for x, y in zip(a, b, strict=True)])
    assert t.advance() == (None, True)
    t.request(0, 0)
    t.receive(10 * MS, None, 9, [10] * 30)
    t.complete(10 * MS)
    for step in range(1, 8):
        assert t.advance() == (10, step == 7)
    t.request(7, 250 * MS)
    t.receive(260 * MS, 8, 0, [20] * 5)
    t.receive(265 * MS, 9, 1, [21])
    t.complete(270 * MS)
    # A previous observation's revision 9 cannot block this new plan.
    # The single-row refinement must not reset the horizon to one.
    assert t.advance() == (15, False)
    assert t.advance() == (21, False)
    assert t.advance() == (15, True)
    t.request(10, 350 * MS)
    t.receive(365 * MS, None, 0, [30])
    t.complete(365 * MS)
    trace, metrics = t.finish(380 * MS)
    assert (metrics["blended"], metrics["replaced"]) == (5, 1)
    assert replay(trace, metrics["wall_ns"]) == metrics


@pytest.fixture
def command(monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    return [sys.executable, "-S", "-m", "tools.dexjoco2_common.leaderboard"]


def test_cli_without_site_packages(tmp_path, command):
    summary = json.loads(subprocess.check_output([*command, "check"]))
    assert summary["episodes_per_mode"] == 2700 and summary["variants"] == 180
    output = tmp_path / "small.jsonl"
    with output.open("w") as stream:
        subprocess.run([*command, "manifest", "--mode", "sync", "--task", "insert_usb"], stdout=stream, check=True)
    assert len(output.read_text().splitlines()) == 150
    failed = subprocess.run([*command, "verify-manifest", "--mode", "sync", output], capture_output=True)
    assert failed.returncode == 1 and b"Missing" in failed.stderr
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        parse('{"protocol":0,"protocol":1}')


def test_cli_async_replay(tmp_path, command):
    attempt = tmp_path / "attempt.json"
    attempt.write_bytes(subprocess.check_output([*command, "example", "--mode", ASYNC]))
    check = [*command, "verify-timing", attempt]
    report = json.loads(subprocess.check_output(check))
    assert report["replay_match"] and report["timing"]["applied_actions"] == 1
    record = json.loads(attempt.read_bytes())
    record["timeline"]["steps"][-1][0] = False  # Equal to 0 in Python, distinct on the wire.
    attempt.write_text(json.dumps(record))
    assert subprocess.run(check, capture_output=True).returncode == 1


def declare(folder, mode="sync", scope="single_frozen", isolation="bubblewrap", tier="full"):
    ex = example(mode, tier)
    env = dict(evaluator_sha256="a" * 64, policy_packages_sha256="b" * 64, policy_python="3.12",
               evaluator_python="3.11", sim_python="3.11", cpu="Example", driver="580",
               architecture="x86_64", slots=[dict(sim="Test", policy="cpu", shared=False)], torch_memory_mib=None)
    run = dict(ex["run"], policy_scope=scope, isolation=isolation, environment_sha256=digest(env),
               model_name="Test", model_version="2", method_type="agent_vla")
    folder.mkdir()
    (folder / "run.json").write_text(canonical(run))
    (folder / "environment.json").write_text(canonical(env))
    (folder / "policy.log").write_text("private")
    return run


def write_attempt(folder, case, row):
    count, signals, measurements = TASKS[case["task"]]
    dim = 62 if case["operation_mode"] == "bimanual" else 31
    state = ([0.] * 25 + [1., 0., 0., 0., 1., 0.]) * (dim // 31)
    actions = [state.copy() for _ in range(30)]
    held, target = 0, None
    if case["mode"] == ASYNC:
        held = sum(1 << i for i in range(30) if i < 3 or i % 3)
        actions[:3] = [[0.] * dim] * 3
        target = ([0., 0., 0., 1.] + [0.] * 25) * 2
    if case["condition"] == "randomized":
        actions[-3][0] = actions[-2][0] = actions[-1][0] = math.pi
    recipe = dict(type="scene_layout", layout=dict(task=case["task"], seed=case["physics_seed"]))
    reset = dict(recipe=recipe, world_from_midpoint=[[int(i == j) for i in range(4)] for j in range(4)])
    ack = dict(seed=case["physics_seed"], recipe_sha256=digest(recipe), judgement_sha256=digest(case["task"]))
    frames = [dict.fromkeys((signals + " " + measurements).split(), 0) | dict(tick=t) for t in (0, 60, 120)]
    record = dict(result=row, reset=ack, worker_log="private")
    evidence = pack(actions, [state] * 3, [[0., 0., 0., 1., 0., 0., 0.] * count] * 3, frames,
                    held, target, reset, record, [f"/World/Objects/{i}" for i in range(count)])
    path = folder / "attempts" / row["case_sha256"]
    path.mkdir(parents=True)
    (path / "1.json").write_text(canonical(record | evidence))


def write_shard(folder, run, shard):
    cases = list(manifest(run["mode"], tier=run["evaluation"], shard=shard, shards=2))
    rows = list(results(cases, run, lambda c: c["condition"] == "standard"))
    if run["mode"] == ASYNC and run["evaluation"] == "core":
        # The tenth prediction never arrives. The same nine targets were applied.
        clock = Timeline(False, True)
        for step in range(30):
            _, send = clock.advance()
            if send:
                stamp = step * 60 * MS
                clock.request(step, stamp)
                if step < 27:
                    clock.receive(stamp + 80 * MS, None, 0, [step])
                    clock.complete(stamp + 80 * MS)
        clock.cancel()
        trace, timing = clock.finish(2000 * MS)
        assert replay(trace, timing["wall_ns"]) == timing
        rows[0].update(timing=timing, inference_count=9, inference_ns=720 * MS)
    for case, row in zip(cases, rows, strict=True):
        write_attempt(folder, case, row)
    path = folder / "results.jsonl"
    path.write_text("".join(canonical(r) + "\n" for r in rows))
    return path


@pytest.mark.parametrize("mode,scope,isolation", [
    ("sync", "single_frozen", "bubblewrap"), (ASYNC, "task_specific", "bubblewrap"),
    ("sync", "single_frozen", "trusted-local"), (ASYNC, "single_frozen", "trusted-local"),
])
def test_score_export_validate(tmp_path, command, mode, scope, isolation):
    a, b = tmp_path / "a", tmp_path / "b"
    path = tmp_path / "submission.zip"
    tier = "core" if isolation == "trusted-local" else "full"
    run = declare(a, mode, scope, isolation, tier)
    declare(b, mode, scope, isolation, tier)
    files = [write_shard(b, run, 1), write_shard(a, run, 0)]

    def cli(*args):
        return json.loads(subprocess.check_output([*command, *args]))

    report = cli("score", "--run", a / "run.json", *files)
    result = cli("export", "--run", b, "--run", a, "--team", "Bench", "--output", path, "--access", "closed",
                 "--comparison-id", "hands", "--comparison-type", "modality", "--project-url", "https://example.org")
    verified = cli("validate", path)
    assert result["size_bytes"] == path.stat().st_size
    assert result["eligible"] == (scope == "single_frozen")
    assert verified["isolation"] == result["isolation"] == isolation
    assert verified["evaluation_source"] == result["evaluation_source"] == "community"
    assert verified["metrics"] == report and report["run"] == run
    assert verified["submission"]["comparison_id"] == "hands" and result["view"] == "visuotactile"
    for field in ("model_name", "model_version", "method_type"):
        assert verified["submission"][field] == result[field] == run[field]
    ranked = cli("rank", path).get(mode)
    assert bool(ranked) == result["eligible"]
    if ranked:
        assert ranked[0]["performance"] == report["performance"]
        assert ranked[0]["delivered_hz"] == ranked[0]["used_hz"] == run["delivered_hz"]
        assert ranked[0]["model_version"] == "2" and ranked[0]["evaluation"] == tier
    assert report["results"]["episodes"] == (900 if tier == "core" else 2700)
    assert report["results"]["mean"] == 0.5 and report["results"]["std"] == (None if tier == "core" else 0)
    assert {k: v["mean"] for k, v in report["breakdown"]["by_condition"].items()} == {"standard": 1, "randomized": 0}
    assert ("async" in report["performance"]) == (mode == ASYNC)
    assert "local" not in report["performance"]
    if mode == ASYNC:
        timing = report["performance"]["async"]
        assert report["performance"]["latency_ms"] == dict(mean=80, p50=80, p95=80, p99=80)
        assert timing["hold_rate"] == .7 and timing["rtf"] == .5 and timing["mean_action_age_ms"] == 100
        if tier == "core":
            assert timing["cancelled_requests"] == 2 and timing["cancelled_s"] == .76
        else:
            assert "cancelled_requests" not in timing
    with ZipFile(path) as archive:
        assert set(archive.namelist()) == LIMITS.keys()
        entries = {name: archive.read(name) for name in LIMITS}
    if mode == "sync" and tier == "core":
        next((a / "attempts").glob("*/1.json")).unlink()
        incomplete = tmp_path / "incomplete.zip"
        with pytest.raises(ValueError, match="Missing or oversize final attempt"):
            export([a, b], METADATA, incomplete)
        assert not incomplete.exists()
    assert b"private" not in entries["replay.jsonl"]
    index = entries["replay.jsonl"].splitlines()
    assert len(index) == report["results"]["episodes"]
    randomized, standard = map(parse, index[:2])
    assert "recipe" not in randomized and digest(standard["recipe"]) == randomized["recipe_sha256"]
    assert standard["action_dtype"] == "float32" and randomized["action_dtype"] == "float64"
    case = next(c for c in manifest(mode) if c["episode_id"] == randomized["episode_id"])
    actions, robot, poses = decode(case, randomized, entries["trajectories.bin"][:block_size(case, randomized)])
    assert len(robot) == len(poses) == 3 and len(actions) == 30 and actions[-1][0] == math.pi
    assert (actions[0] is None) == (mode == ASYNC)
    for name, replacement in (
            ("submission.json", canonical(dict(verified["submission"], method_type="il"))),
            ("metrics.json", b'{"mean":1}'), ("run.json", canonical(dict(run, system_id="another"))),
            ("environment.json", b'{}'), ("results.jsonl", b'{}'),
            ("submission.json", b'{"verification":"official"}'), ("../private", b"private"),
            ("replay.jsonl", entries["replay.jsonl"].replace(b'"tick":60', b'"tick":64', 1)),
            ("trajectories.bin", b'X' + entries["trajectories.bin"][1:]),
            ("trajectories.bin", entries["trajectories.bin"] + b"trailing")):
        with ZipFile(path, "w") as archive:
            for key, value in (entries | {name: replacement}).items():
                archive.writestr(key, value)
        with pytest.raises(ValueError):
            validate(path)


def test_export_rejects_missing_conflicting_and_private_shards(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    path = tmp_path / "submission.zip"
    run = declare(a)
    declare(b)
    for fields in (dict(evaluation_source="official"), dict(comparison_type="modality"),
                   dict(method_type="il"), dict(model_name="New"), dict(model_version="3"),
                   dict(access="partial"), dict(project_url="file:///local")):
        with pytest.raises(ValueError):
            export([a], dict(METADATA, **fields), path)
    write_shard(a, run, 0)
    with pytest.raises(ValueError, match="Missing"):
        export([a], METADATA, path)
    with pytest.raises(ValueError, match="duplicate|Too many"):
        export([a, a], METADATA, path)
    for override in (dict(system_id="other-model"), dict(isolation="trusted-local")):
        (b / "run.json").write_text(canonical(dict(run, **override)))
        with pytest.raises(ValueError, match="Shard mismatch"):
            export([a, b], METADATA, path)
    for invalid in (dict(run, isolation="official"), {k: v for k, v in run.items() if k != "isolation"}):
        (a / "run.json").write_text(canonical(invalid))
        with pytest.raises(ValueError, match="isolation"):
            export([a], METADATA, path)
    for fields in (dict(suite=Suite((40, 41, 42)).name), dict(evaluation="diagnostic"), dict(evaluation="quick")):
        (a / "run.json").write_text(canonical(dict(run, **fields)))
        with pytest.raises(ValueError):
            export([a], METADATA, path)
    (a / "run.json").write_text(canonical(dict(run, used_hz={})))
    with pytest.raises(ValueError, match="Tactile delivery"):
        export([a], METADATA, path)
    assert not path.exists()


def test_model_slots_and_full_precedence(monkeypatch):
    from tools.dexjoco2_common.leaderboard import submission

    def entry(tier, sensor, mean, *, mode="sync", hz=30, version="1", team="Bench"):
        rates = tactile_rates(hz if sensor in ("wrench", "both") else None,
                              hz if sensor in ("deform", "both") else None)
        run = dict(mode=mode, isolation="bubblewrap", delivered_hz=rates, used_hz=rates, evaluation=tier,
                   model_name="Test", model_version=version, method_type="il")
        if mode == ASYNC:
            run["async_settings"] = dict(ASYNC_SETTINGS)
        metrics = dict(run=run, input=sensor, eligible=True, performance={}, view="visuotactile" if rates else "vision",
                       results=dict(mean=mean, std=None if tier == "core" else .01, episodes=900 if tier == "core" else 2700))
        data = dict(METADATA, model_name="Test", model_version=version, team=team, results_sha256=digest(metrics))
        return dict(submission=data, metrics=metrics, **submission._summary(metrics))

    monkeypatch.setattr(submission, "validate", lambda item: item)
    entries = [entry("core", "vision", .99), entry("full", "vision", .6),
               entry("core", "wrench", .9), entry("full", "wrench", .7, hz=120),
               entry("full", "deform", .7), entry("full", "both", .8),
               entry("core", "wrench", .6, mode=ASYNC)]
    boards = submission.rank(entries)
    assert set(boards) == {"sync", ASYNC}
    assert [(r["rank"], r["input"]) for r in boards["sync"]] == [(1, "wrench")]
    assert boards[ASYNC][0]["mean"] == .6
    assert submission.rank(entries, "visuotactile") == boards
    assert submission.rank(entries, "vision")["sync"][0]["mean"] == .6

    entries.extend([entry("core", "vision", .95, version="2", team="BENCH"),
                    entry("full", "both", .95, team="Other"), entry("full", "vision", .91, team="Third")])
    boards = submission.rank(entries)
    assert submission.rank(reversed(entries)) == boards
    assert [(r["rank"], r["mean"]) for r in boards["sync"]] == [(1, .95), (1, .95), (3, .91)]
    winner = boards["sync"][0]
    assert (winner["input"], winner["model_version"], winner["evaluation"]) == ("vision", "2", "core")
    assert submission.rank(entries, "visuotactile")["sync"][1]["input"] == "wrench"


def test_private_timing_requires_matching_suite(tmp_path):
    seeds = tmp_path / "seeds.json"
    seeds.write_text("[11,12,13]")
    suite = Suite.from_file(seeds)
    record = example(ASYNC)
    case = next(manifest(ASYNC, tasks=["insert_usb"], suite=suite))
    record["result"].update(episode_id=case["episode_id"], case_sha256=digest(case))
    assert verify_timing(record, suite=suite)["replay_match"]
    with pytest.raises(ValueError):
        verify_timing(record)
    for bad in ("[12,12,13]", "[2741,5189,9323]", "[2741,12,13]", "{}"):
        seeds.write_text(bad)
        with pytest.raises(ValueError):
            Suite.from_file(seeds)
