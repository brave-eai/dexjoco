"""Leaderboard conformance tests. Only the optional Raw rebuild needs the simulator environment."""

from collections import Counter
from copy import deepcopy
import json
import math
from pathlib import Path
import random
import subprocess
import sys

import pytest

from tools.dexjoco2_common.leaderboard.__main__ import example
from tools.dexjoco2_common.leaderboard.bundle import HZ, digest, load_catalog, load_fixtures, parse, time_limit
from tools.dexjoco2_common.leaderboard.freeze import success_ticks
from tools.dexjoco2_common.leaderboard.manifest import PUBLIC, Suite, manifest, validate_manifest
from tools.dexjoco2_common.leaderboard.protocol import (
    ASYNC, ASYNC_SETTINGS, earliest_step, end_message, observation_header, reset_message, sample_ticks,
    tactile_rates, validate_action, validate_observation, wire_blocks,
)
from tools.dexjoco2_common.leaderboard.scoring import ERRORS, score, validate_result, validate_run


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


def test_public_pairs_modes_and_balanced_instructions(cases):
    other = list(manifest("real_time_async"))
    assert len(cases) == len({row["episode_id"] for row in cases}) == 2700
    assert len({row["physics_seed"] for row in cases}) == 1350
    assert PUBLIC == (2741, 5189, 9323)
    assert Counter(row["seed"] for row in cases) == dict.fromkeys(PUBLIC, 900)
    assert digest(cases) == "bb36237a954196debf6f39256942ea5b1eb675c40ac083ab415da755d54a6256"
    assert digest(other) == "1b92646d38c880f0048a1e65ac5961d5f694559b11c7ac6b66bc0d1b77fdee90"
    for row, async_row in zip(cases, other, strict=True):
        assert row["episode_id"] != async_row["episode_id"]
        assert dict(row, mode=async_row["mode"], episode_id=async_row["episode_id"]) == async_row
    tasks = load_catalog()[0]["tasks"]
    for standard, randomized in zip(cases[::2], cases[1::2], strict=True):
        task = tasks[standard["task"]]
        for key in ("pair_id", "physics_seed", "policy_seed", "fixture_sha256", "cameras", "limit_ticks"):
            assert standard[key] == randomized[key]
        assert standard["instruction_id"] == 0 and standard["instruction"] == task["instruction"]
        assert standard["visual_seed"] is standard["language_seed"] is None
        assert randomized["instruction"] == task["variants"][randomized["instruction_id"] - 1]
        assert len({randomized[k + "_seed"] for k in ("physics", "visual", "language", "policy")}) == 4
    for name, task in tasks.items():
        rows = [r for r in cases if r["task"] == name and r["condition"] == "randomized"]
        assert len(set(task["variants"])) == 10
        assert sorted(Counter(r["instruction"] for r in rows).values()) == [7] * 5 + [8] * 5
        for seed in PUBLIC:
            distribution = Counter(r["instruction"] for r in rows if r["seed"] == seed)
            assert sorted(distribution.values()) == [2] * 5 + [3] * 5
    for name, tokens in {"safe_unlocking": ("12", "confirm", "clockwise"),
                         "unlock_phone": ("123",), "childproof_bottle": ("counterclockwise",),
                         "cabinet_retrieval": ("corn", "apple"), "hanoi": ("medium", "small", "large")}.items():
        assert all(all(t in text.lower() for t in tokens) for text in tasks[name]["variants"])


def test_repeatability_sharding_and_subsets(cases):
    names = list(reversed(load_catalog()[0]["tasks"]))
    shards = [list(manifest("sync", tasks=names, shard=i, shards=7)) for i in range(7)]
    combined = [row for shard in shards for row in shard]
    random.Random(123).shuffle(combined)
    validate_manifest(combined, "sync")
    assert all(set(Counter(r["pair_id"] for r in part).values()) == {2} for part in shards)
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
    for case in cases:
        ok = succeeds(case)
        yield dict(protocol=case["protocol"], episode_id=case["episode_id"], case_sha256=digest(case),
                   run_sha256=run_hash, attempt=1, outcome="success" if ok else "failure",
                   elapsed_ticks=120, first_success_tick=120 if ok else None,
                   inference_count=10, inference_ns=800_000_000)


@pytest.mark.parametrize("ok", [True, False])
def test_extremes(cases, ok):
    run = example()["run"]
    report = score(run, results(cases, run, lambda _: ok))
    assert report["eligible"] and report["episodes"] == 2700
    assert report["mean"] == float(ok) and report["std"] == 0
    assert report["mean_success_s"] == (1 if ok else None)
    assert report["mean_inference_ms"] == 80


def test_weighting_and_sample_std(cases):
    run = example()["run"]
    rows = results(cases, run, lambda case: case["seed"] == PUBLIC[2] or
                   (case["seed"] == PUBLIC[1] and case["condition"] == "standard"))
    report = score(run, reversed(list(rows)))
    assert list(report["by_seed"].values()) == [0, 0.5, 1]
    assert report["mean"] == report["std"] == 0.5
    assert report["by_condition"] == {"standard": 2 / 3, "randomized": 1 / 3}
    assert report["by_arm"] == {"bimanual": 0.5, "single_right": 0.5}
    assert all(row["mean"] == 0.5 for row in report["by_task"].values())
    run["policy_scope"] = "task_specific"
    report = score(run, results(cases, run, lambda case: case["task"] == "insert_usb"))
    assert report["mean"] == 1 / 18 and not report["eligible"]


def test_incomplete_or_mixed_results_never_score(cases):
    run = example()["run"]
    rows = list(results(cases, run, lambda _: False))
    with pytest.raises(ValueError, match="Missing 1 episodes"):
        score(run, rows[:-1])
    for more in (rows[:1], [dict(rows[0], episode_id="extra")]):
        with pytest.raises(ValueError, match="Unexpected or duplicate"):
            score(run, rows + more)
    for override in [dict(protocol="wrong"), dict(attempt=False), dict(case_sha256="fake"),
                     dict(run_sha256="fake"), dict(inference_ns=math.nan), dict(score=1),
                     *(dict(outcome=outcome) for outcome in ERRORS)]:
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
                     dict(external_data=[" "]), dict(delivered_hz={}), dict(used_hz={"deform_map": 60})):
        with pytest.raises(ValueError):
            validate_run(dict(run, **override), Suite())


def test_last_success_tick_and_early_timeout(cases):
    case = cases[0]
    run = example()["run"]
    row = next(results(cases, run, lambda _: False))
    end = case["limit_ticks"]
    validate_result(dict(row, outcome="timeout", elapsed_ticks=end), case, digest(run))
    win = dict(row, outcome="success", elapsed_ticks=end, first_success_tick=end)
    validate_result(win, case, digest(run))
    for bad in (dict(row, outcome="timeout"), dict(row, first_success_tick=1),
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


def test_latency_probe_uses_virtual_time():
    from tools.repo.leaderboard_probe import delay_probe

    slow = delay_probe([45_000_000] * 120, 80_000_000)
    fast = delay_probe([20_000_000] * 120, 80_000_000)
    assert slow["early_on_receipt"] == 118 and fast["early_on_receipt"] == 0
    assert slow["delay_steps"] == fast["delay_steps"] == 3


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


def test_cli_async_scoring_from_shards(tmp_path, command):
    run = dict(example()["run"], mode=ASYNC, async_settings=ASYNC_SETTINGS)
    declaration = tmp_path / "run.json"
    declaration.write_text(json.dumps(run))
    files = []
    for i in (1, 0):
        cases = manifest(run["mode"], shard=i, shards=2)
        rows = results(cases, run, lambda case: case["condition"] == "standard")
        path = tmp_path / f"{i}.jsonl"
        # Ten 80 ms single-target inferences in 30 control steps. The final target is too late.
        timing = dict(wall_ns=2_000_000_000, trace_sha256="f" * 64, latency_ns=[80_000_000] * 10,
                      held_steps=21, age_steps=27, offered=10, expired=0, replaced=0, unused=1, dropped_windows=0)
        path.write_text("".join(json.dumps(dict(r, timing=timing)) + "\n" for r in rows))
        files.append(path)
    report = json.loads(subprocess.check_output([*command, "score", "--run", declaration, *files]))
    assert report["episodes"] == 2700 and report["mean"] == 0.5 and report["std"] == 0
    assert report["by_condition"] == {"standard": 1, "randomized": 0}
    assert report["timing"]["latency_ms"] == dict(p50=80, p95=80, p99=80)
    assert report["timing"]["hold_rate"] == .7 and report["timing"]["rtf"] == .5
    assert report["timing"]["mean_action_age_ms"] == 100
