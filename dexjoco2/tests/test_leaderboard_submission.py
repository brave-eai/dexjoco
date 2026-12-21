"""Offline public export, independent rescoring and private-suite separation."""

import json
import subprocess
import sys
from zipfile import ZipFile

import pytest

from tools.dexjoco2_common.leaderboard.__main__ import example, verify_timing
from tools.dexjoco2_common.leaderboard.bundle import canonical, digest
from tools.dexjoco2_common.leaderboard.manifest import Suite, manifest
from tools.dexjoco2_common.leaderboard.protocol import ASYNC
from tools.dexjoco2_common.leaderboard.submission import LIMITS, export, validate

CLI = [sys.executable, "-S", "-m", "tools.dexjoco2_common.leaderboard"]
METADATA = dict(method="Test", team="Bench", code="https://example.org/code")


def declare(folder, mode="sync", scope="single_frozen", isolation="bubblewrap"):
    ex = example(mode)
    env = dict(evaluator_sha256="a" * 64, policy_packages_sha256="b" * 64, policy_python="3.12",
               evaluator_python="3.11", sim_python="3.11", cpu="Example", driver="580",
               architecture="x86_64", slots=[dict(sim="Test", policy="cpu", shared=False)], torch_memory_mib=None)
    run = dict(ex["run"], policy_scope=scope, isolation=isolation, environment_sha256=digest(env))
    folder.mkdir()
    (folder / "run.json").write_text(canonical(run))
    (folder / "environment.json").write_text(canonical(env))
    (folder / "policy.log").write_text("private")
    return run


def write_results(folder, run, shard, shards):
    ex = example(run["mode"])["result"]
    with (folder / "results.jsonl").open("w") as stream:
        for case in manifest(run["mode"], shard=shard, shards=shards):
            success = case["condition"] == "standard"
            row = dict(ex, episode_id=case["episode_id"], case_sha256=digest(case), run_sha256=digest(run),
                       elapsed_ticks=14, outcome="success" if success else "failure",
                       first_success_tick=14 if success else None)
            if run["mode"] == "sync":
                row.update(inference_count=4, inference_ns=10_000_000)
            stream.write(canonical(row) + "\n")


@pytest.mark.parametrize(("mode", "scope", "isolation"), [
    ("sync", "single_frozen", "bubblewrap"), (ASYNC, "task_specific", "bubblewrap"),
    ("sync", "single_frozen", "trusted-local"), (ASYNC, "single_frozen", "trusted-local"),
])
def test_export_shards_and_verify_without_site_packages(tmp_path, mode, scope, isolation):
    folders = [tmp_path / "one", tmp_path / "two"]
    path = tmp_path / "submission.zip"
    for shard, folder in enumerate(folders):
        run = declare(folder, mode, scope, isolation)
        write_results(folder, run, shard, 2)
    result = json.loads(subprocess.check_output([*CLI, "export", "--run", folders[1], "--run", folders[0],
                                                "--method", "Test", "--team", "Bench", "--output", path]))
    assert result["eligible"] == (scope == "single_frozen")
    assert result["isolation"] == isolation and result["verification"] == "community"
    assert result["mean"] == .5 and result["episodes"] == 2700
    report = json.loads(subprocess.check_output([*CLI, "validate", path]))
    assert report["verification"] == "community" and report["metrics"]["run"] == run
    assert report["isolation"] == isolation
    assert report["metrics"]["by_condition"] == dict(standard=1, randomized=0)
    assert ("timing" in report["metrics"]) == (mode == ASYNC)
    with ZipFile(path) as archive:
        assert set(archive.namelist()) == LIMITS.keys()
        entries = {name: archive.read(name) for name in LIMITS}
    for name, replacement in (
            ("metrics.json", b'{"mean":1}'), ("run.json", canonical(dict(run, system_id="another"))),
            ("environment.json", b'{}'), ("results.jsonl", b'{}'),
            ("submission.json", b'{"verification":"official"}'), ("../private", b"private")):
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
    write_results(a, run, 0, 2)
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
    for fields in (dict(suite=Suite((40, 41, 42)).name), dict(evaluation="diagnostic")):
        (a / "run.json").write_text(canonical(dict(run, **fields)))
        with pytest.raises(ValueError):
            export([a], METADATA, path)
    assert not path.exists()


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
