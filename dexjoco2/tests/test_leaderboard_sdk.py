"""Policy SDK, independent process launch and synthetic checks."""

from concurrent.futures import CancelledError
from contextlib import closing
import json
import os
from pathlib import Path
import socket
import struct
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from dexjoco2_common.leaderboard import ActionChunk, Observation, Policy
from dexjoco2_common.leaderboard.manifest import Suite, manifest
from dexjoco2_common.leaderboard.protocol import ASYNC, reset_message, validate_action
from dexjoco2_common.leaderboard.scoring import validate_run
from dexjoco2_common.leaderboard.transport import Frames
from dexjoco2_common.tacmap_image import TACMAP_ENCODING
from tools.leaderboard import options, runtime
from tools.leaderboard.policy import PolicyClient, launch_command
from tools.leaderboard.preflight import main, synthetic
from tools.leaderboard.reporting import report

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/leaderboard"


@pytest.mark.parametrize(("name", "flags", "parts"), [
    ("hold_policy", [], 2),
    ("rgb_policy", [], 2),
    ("action_chunk_policy", [], 1),
    ("async_policy", ["--mode", ASYNC], 4),
    ("tactile_policy", ["--mode", ASYNC, "--deform-map", "120", "--finger-wrench", "60",
                        "--compress-deform"], 2),
    ("tactile_policy", ["--deform-map", "mm", "--finger-wrench"], 2),
])
def test_examples_without_simulator(name, flags, parts, capsys):
    main(["--trusted-local", "--policy-script", str(EXAMPLES / (name + ".py")), *flags])
    checks = json.loads(capsys.readouterr().out)["checks"]
    assert [check["action_dim"] for check in checks] == [31, 62]
    assert all(check["parts"] == parts and min(check["latency_ms"]) > 0 for check in checks)


@pytest.mark.parametrize("flag,value", [
    ("--policy-startup-timeout", "0"), ("--policy-startup-timeout", "inf"),
    ("--policy-timeout", "-1"), ("--policy-timeout", "nan"),
    ("--policy-heartbeat-timeout", "-1"), ("--policy-heartbeat-timeout", "inf"),
])
def test_preflight_rejects_invalid_timeouts(flag, value):
    with pytest.raises(SystemExit) as exc:
        main(["--trusted-local", flag, value])
    assert exc.value.code == 2


def test_preflight_separate_startup_deadline(tmp_path, capsys):
    script = tmp_path / "agent.py"
    script.write_text("""import time
from dexjoco2_common.leaderboard.service import Hold, serve
class Agent(Hold):
    def __init__(self):
        time.sleep(.4)
serve(Agent)
""")
    args = ["--trusted-local", "--task", "insert_usb", "--policy-script", str(script)]
    main([*args, "--policy-timeout", ".2", "--policy-heartbeat-timeout", "0"])
    assert len(json.loads(capsys.readouterr().out)["checks"]) == 1
    with pytest.raises(SystemExit) as exc:
        main([*args, "--policy-startup-timeout", ".1", "--policy-timeout", "0"])
    assert exc.value.code == 1 and "hello failed" in capsys.readouterr().err


def test_preflight_async_process_lifetime(tmp_path, capsys):
    script = tmp_path / "policy.py"
    script.write_text("""from pathlib import Path
from dexjoco2_common.leaderboard import Policy, serve
class Probe(Policy):
    def __init__(self):
        with Path(__file__).with_suffix(".log").open("a") as log:
            print("init", file=log)
    def reset(self, episode):
        self.steps = []
    def predict(self, obs):
        self.steps.append(obs.step)
        return obs.state
    def end(self):
        assert self.steps == [0, 3]
serve(Probe)
""")
    main(["--trusted-local", "--policy-script", str(script), "--mode", ASYNC])
    assert json.loads(capsys.readouterr().out)["async_settings"]["reset"] == "reuse_process"
    assert script.with_suffix(".log").read_text().splitlines() == ["init"]


def test_observation_and_action_chunk():
    case = next(manifest(ASYNC, tasks=["cabinet_retrieval"]))
    episode = reset_message(case, "test", {"finger_wrench": 120, "deform_map": 30})
    header, buffers = synthetic(episode, 0, 1)
    data = {s["name"]: buf for s, buf in zip(header["buffers"], buffers, strict=True)}
    obs = Observation.decode(episode, header, data)
    assert obs.instruction == case["instruction"] and obs.sides == ("right", "left")
    assert list(obs.images) == ["ego"] and obs.state.shape == (62,)
    assert obs.finger_wrench.shape == (4, 2, 5, 6) and obs.deform_map.shape == (1, 2, 5, 240, 240)
    assert obs.deform_map.dtype == np.uint8 and not obs.state.flags.writeable
    assert obs.fresh["finger_wrench"].dtype == np.bool_
    assert obs.sample_valid["finger_wrench"] == [False, False, False, True]

    class Chunk(Policy):
        def predict(self, observation):
            return ActionChunk(observation.state, target_step=3, revision=4)

    model = Chunk()
    model.episode = episode
    message = model.act(header, data)
    validate_action(episode, message, 0)
    assert message["target_step"] == 3 and message["revision"] == 4


@pytest.mark.parametrize("result", ["[0] * 3", "[float('nan')] * 31", "[]", "[True] * 31"])
def test_invalid_output_fails_self_check(tmp_path, result):
    script = tmp_path / "bad.py"
    script.write_text(f"""from dexjoco2_common.leaderboard import Policy, serve
class Invalid(Policy):
    def predict(self, obs):
        return {result}
serve(Invalid)
""")
    with pytest.raises(SystemExit) as exc:
        main(["--trusted-local", "--policy-script", str(script)])
    assert exc.value.code == 1


def test_project_hash_includes_modules_config_and_weights(tmp_path):
    with pytest.raises(ValueError, match="policy.py"):
        runtime.identity(tmp_path, None)
    (tmp_path / "policy.py").write_text("pass")
    for name in ("model.py", "config.json", "weights.bin"):
        prev = runtime.identity(tmp_path, None)
        (tmp_path / name).write_bytes(b"x")
        assert prev != runtime.identity(tmp_path, None)
    (tmp_path / "link").symlink_to(tmp_path / "model.py")
    with pytest.raises(ValueError):
        runtime.identity(tmp_path, None)


def test_device_mapping_and_visible_nodes(monkeypatch):
    inventory = {"cuda:2": dict(uuid="GPU-abcd", node="/dev/nvidia7")}
    monkeypatch.setattr(runtime, "inventory", lambda: inventory)
    assert runtime.policy_devices("cuda:2", 2) == ["cuda:2", "cuda:2"]
    assert runtime.policy_devices("cuda:2,cuda:1", 2) == ["cuda:2", "cuda:1"]
    for invalid in ("cuda", "gpu:1", "cuda:2,cpu,cpu", "cpu,"):
        with pytest.raises(ValueError):
            runtime.policy_devices(invalid, 2)
    project = EXAMPLES / "torch_policy"
    cmd, env = launch_command(sys.executable, project, None, trusted_local=False, device="cuda:2", memory_mib=1024)
    assert "/dev/nvidia7" in cmd and "/dev/nvidia2" not in cmd and "/dev/nvidia0" not in cmd
    assert env["CUDA_VISIBLE_DEVICES"] == "GPU-abcd" and env["DEXJOCO_POLICY_DEVICE"] == "cuda:0"
    assert env["DEXJOCO_TORCH_MEMORY_MIB"] == "1024" and cmd[-1] == "/project/policy.py"
    cmd, env = launch_command(sys.executable, project, None, trusted_local=False)
    assert "--dev-bind" not in cmd and env["CUDA_VISIBLE_DEVICES"] == ""
    for device, limit in (("cpu", 1), ("cuda:2", -1), ("cuda:1", None)):
        with pytest.raises(ValueError):
            launch_command(sys.executable, project, None, trusted_local=False, device=device, memory_mib=limit)


@pytest.mark.skipif(os.getenv("DEXJOCO_TEST_BWRAP") != "1", reason="Requires unprivileged user namespaces")
def test_read_only_project_and_sibling_module(tmp_path, capsys, monkeypatch):
    secret = tmp_path / "trace.jsonl"
    secret.write_text("private")
    project = tmp_path / "model"
    project.mkdir()
    (project / "local_model.py").write_text("from dexjoco2_common.leaderboard.service import Hold as Model")
    (project / "policy.py").write_text(f"""import os
from pathlib import Path
from dexjoco2_common.leaderboard import serve
from local_model import Model
assert not Path({str(secret)!r}).exists()
assert not Path('/proc/{os.getpid()}').exists()
assert 'DEXJOCO_TEST_BWRAP' not in os.environ
assert "TEST_API_TOKEN" not in os.environ
if "DEXJOCO_API_MODEL" in os.environ:
    import socket
    assert os.environ["DEXJOCO_API_KEY"] == "dummy-token"
    assert Path("/etc/resolv.conf").is_file()
    port = int(Path(__file__).with_name("port").read_text())
    with socket.create_connection(("127.0.0.1", port), timeout=2) as api:
        api.sendall(b"ready")
else:
    assert "DEXJOCO_API_KEY" not in os.environ
try:
    Path(__file__).with_name("secret").write_text("unexpected")
except OSError:
    pass
else:
    raise ValueError("Writable project")
serve(Model)
""")
    main(["--policy-dir", str(project)])
    assert json.loads(capsys.readouterr().out)["system_id"].startswith("project-")
    monkeypatch.setenv("TEST_API_TOKEN", "dummy-token")
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        server.settimeout(2)
        (project / "port").write_text(str(server.getsockname()[1]))
        main(["--policy-dir", str(project), "--task", "insert_usb",
              "--api-model", "example/agent-42", "--api-key-env", "TEST_API_TOKEN"])
        with server.accept()[0] as connection:
            assert connection.recv(5, socket.MSG_WAITALL) == b"ready"
    output = capsys.readouterr()
    assert "dummy-token" not in output.out + output.err
    assert json.loads(output.out)["api_model"] == "example/agent-42"
    assert not (project / "secret").exists()


@pytest.mark.skipif(os.getenv("DEXJOCO_TEST_CUDA") != "1", reason="Requires NVIDIA, PyTorch and Bubblewrap")
def test_isolated_cuda_device_and_allocator(tmp_path, capsys):
    script = tmp_path / "gpu.py"
    script.write_text("""from dexjoco2_common.leaderboard import Policy, serve
class DevicePolicy(Policy):
    def __init__(self):
        import torch
        assert self.device == "cuda:0" and torch.cuda.device_count() == 1
        fraction = torch.cuda.get_per_process_memory_fraction(0)
        assert abs(fraction * torch.cuda.get_device_properties(0).total_memory - 1024**3) < 2
        self.torch = torch

    def predict(self, obs):
        state = self.torch.tensor(obs.state, device=self.device)
        assert state.is_cuda
        return state.cpu().numpy()
serve(DevicePolicy)
""")
    main(["--policy-script", str(script), "--mode", ASYNC, "--policy-device", "cuda:0",
          "--policy-memory-mib", "1024"])
    assert [r["action_dim"] for r in json.loads(capsys.readouterr().out)["checks"]] == [31, 62]


def test_transport_partial_send_receive_and_eof():
    reader, writer = os.pipe()
    try:
        os.write(writer, struct.pack("!i", 2) + b"x")
        with pytest.raises(TimeoutError):
            Frames(reader).within(0.05).recv_bytes(1024)
        with pytest.raises(TimeoutError):
            Frames(writer).within(0.05).send_bytes(bytes(2**21))
    finally:
        os.close(reader)
        os.close(writer)
    for length, error in ((10, EOFError), (-1, ValueError), (1025, ValueError)):
        reader, writer = os.pipe()
        os.write(writer, struct.pack("!i", length) + b"x")
        os.close(writer)
        try:
            with pytest.raises(error):
                Frames(reader).within(0.2).recv_bytes(1024)
        finally:
            os.close(reader)


def local_policy(folder, script, cancel=None):
    command = launch_command(sys.executable, script, None, trusted_local=True)
    return PolicyClient(command, {}, folder / "policy.log", timeout=5, cancel=cancel)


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
    with closing(local_policy(tmp_path, script)) as policy:
        policy.start(next(manifest("sync", tasks=["insert_usb"])))
        _, buffers = synthetic(policy.reset, 0, 1)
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
            local_policy(tmp_path, script, cancel)
    finally:
        timer.join()
    assert time.monotonic() - start < 4
    with pytest.raises(ProcessLookupError):
        os.kill(int(marker.read_text()), 0)


def test_lerobot_async_single_step_actor():
    from tools.leaderboard.lerobot import LeRobotPolicy

    def single_only(batch):
        raise NotImplementedError

    adapter = LeRobotPolicy.__new__(LeRobotPolicy)
    adapter.model = SimpleNamespace(config=SimpleNamespace(n_action_steps=1),
                                    predict_action_chunk=single_only, select_action=lambda x: x["state"])
    adapter.async_mode = True
    adapter.history = None
    assert adapter._predict({"state": 5}) == 5
    adapter.model.config.n_action_steps = 30
    with pytest.raises(NotImplementedError):
        adapter._predict({"state": 5})


def test_lerobot_adapter_with_local_act_checkpoint(tmp_path, capsys):
    pytest.importorskip("lerobot", minversion="0.7.1")
    import torch
    from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    # This is an untrained CPU fixture. No training dataset or remote weights.
    cfg = ACTConfig(
        device="cpu", push_to_hub=False, pretrained_backbone_weights=None,
        chunk_size=8, n_action_steps=2, use_vae=False, dim_model=32, n_heads=4,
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
    main(["--trusted-local", "--checkpoint", str(path)])
    assert [r["action_dim"] for r in json.loads(capsys.readouterr().out)["checks"]] == [31, 62]
    command = launch_command(sys.executable, None, path, trusted_local=True)
    with closing(PolicyClient(command, {}, tmp_path / "act.log", timeout=60, cancel=None, mode=ASYNC)) as client:
        for task, dim in (("insert_usb", 31), ("cabinet_retrieval", 62)):
            client.start(next(manifest(ASYNC, tasks=[task])))
            for step in (0, 2):
                (message, final), = client.responses(*synthetic(client.reset, step, 1))
                assert final and message["target_step"] is None
                assert np.shape(message["actions"]) == (8, dim)
            client.end()


def test_lerobot_async_diffusion_observation_history(tmp_path):
    pytest.importorskip("lerobot", minversion="0.7.1")
    pytest.importorskip("diffusers")
    import torch
    from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature
    from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.policies.factory import make_pre_post_processors
    from tools.leaderboard.lerobot import LeRobotPolicy

    cfg = DiffusionConfig(
        device="cpu", push_to_hub=False, pretrained_backbone_weights=None,
        n_obs_steps=2, horizon=8, n_action_steps=4, down_dims=(16, 32), num_inference_steps=1,
        resize_shape=(64, 64), input_features={
            "observation.state": PolicyFeature(FeatureType.STATE, (31,)),
            "observation.images.ego": PolicyFeature(FeatureType.VISUAL, (3, 480, 640)),
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (31,))},
        normalization_mapping={k: NormalizationMode.IDENTITY for k in ("STATE", "VISUAL", "ACTION")},
    )
    with torch.random.fork_rng(devices=[]):
        DiffusionPolicy(cfg).save_pretrained(tmp_path)
    for processor in make_pre_post_processors(cfg):
        processor.save_pretrained(tmp_path)
    model = LeRobotPolicy(tmp_path)
    episode = reset_message(next(manifest(ASYNC, tasks=["insert_usb"])), "test", {})
    model.reset(episode)
    for step in (0, 3):
        header, data = synthetic(episode, step, 1)
        buffers = {s["name"]: b for s, b in zip(header["buffers"], data, strict=True)}
        buffers["proprioception"] = struct.pack("<f", step) + buffers["proprioception"][4:]
        actions = model.act(header, buffers)
        assert np.shape(actions) == (4, 31)
        assert [row["observation.state"][0, 0].item() for row in model.history] == [0, step]
    model.reset(episode)
    assert not model.history


@pytest.fixture
def cli(monkeypatch):
    pytest.importorskip("gymnasium")
    from tools.leaderboard import __main__ as evaluate
    monkeypatch.setattr(evaluate.signal, "signal", lambda *_: None)
    return evaluate


@pytest.mark.parametrize("flags,hz,encoding", [
    ([], 30, TACMAP_ENCODING), (["tacmap"], 30, TACMAP_ENCODING), (["mm"], 30, "mm"),
    (["60"], 60, TACMAP_ENCODING), (["120", "--compress-deform"], 120, TACMAP_ENCODING),
    (["120", "--deform-format", "mm", "--compress-deform"], 120, "mm"),
])
def test_deform_cli_configures_each_sim_device(cli, monkeypatch, tmp_path, flags, hz, encoding):
    def capture(cases, run, output, slots, cancel, **kwargs):
        assert run["delivered_hz"] == run["used_hz"] == {"deform_map": hz}
        fmt = {"encoding": encoding, "compression": "lz4" if "--compress-deform" in flags else "none"}
        assert run.get("deform_format") == fmt
        assert [s.worker_factory.keywords["device"] for s in slots] == ["cuda:0", "cuda:1"]
        assert [s.state.device for s in slots] == ["cuda:0", "cuda:1"]
        assert len({s.worker_factory.keywords["pending_exits"] for s in slots}) == len(slots)
        assert kwargs["progress"] == "auto" and "progress" not in run
        for slot in slots:
            assert slot.worker_factory.keywords["pending_exits"] is slot.policy_factory.keywords["pending_exits"]
            assert slot.worker_factory.keywords["rates"] == slot.policy_factory.args[1] == run["delivered_hz"]
            assert slot.worker_factory.keywords["deform"] == slot.policy_factory.keywords["deform"] == fmt
        return report(run, [], {c["episode_id"]: c for c in cases})

    monkeypatch.setattr(cli, "evaluate", capture)
    cli.main(["--trusted-local", "--task", "insert_usb", "--output", str(tmp_path),
              "--sim-devices", "cuda:0,cuda:1", "--policy-script", __file__,
              "--deform-map", *flags, "--used-deform-map", str(hz)])


@pytest.mark.parametrize("flags", [
    ["--deform-format", "mm"], ["--compress-deform"],
    ["--deform-map", "mm", "--deform-format", "tacmap"],
    ["--deform-map", "tacmap", "--deform-format", "mm"],
])
def test_reject_inconsistent_map_options(flags):
    with pytest.raises(SystemExit) as exc:
        main(["--trusted-local", *flags])
    assert exc.value.code == 2


def test_private_seed_file_must_be_hidden(cli, tmp_path, monkeypatch):
    monkeypatch.setattr(options, "has_bubblewrap", lambda: True)
    project = tmp_path / "model"
    project.mkdir()
    seeds = project / "seeds.json"
    seeds.write_text("[11,12,13]")
    flags = ["--private-seeds", str(seeds), "--output", str(tmp_path / "out")]
    for args in (["--policy-dir", str(project)], ["--trusted-local"],
                 ["--trusted-local", "--full", "--model-name", "x", "--model-version", "1", "--method-type", "il"],
                 ["--policy-script", __file__, "--api-model", "example/planner"]):
        with pytest.raises(SystemExit) as exc:
            cli.main([*flags, *args])
        assert exc.value.code == 2


@pytest.mark.parametrize("mode,tier,size", [("sync", "quick", 360), (ASYNC, "core", 900), ("sync", "full", 2700)])
def test_community_tiers_require_explicit_opt_out(cli, tmp_path, monkeypatch, capsys, mode, tier, size):
    def capture(cases, run, output, slots, cancel, **kwargs):
        assert len(cases) == size and run["mode"] == mode
        assert kwargs["progress"] == "off" and "progress" not in run
        assert run["evaluation"] == tier and run["isolation"] == "trusted-local"
        assert slots[0].policy_factory.args[0][0][0] != "bwrap"
        assert slots[0].worker_factory.keywords["rates"] == slots[0].policy_factory.args[1] == {}
        validate_run(run, Suite())
        assert run["model_name"] == "test" and run["method_type"] == "il" and run["model_version"] == "1"
        return report(run, [], {c["episode_id"]: c for c in cases})

    monkeypatch.setattr(options, "has_bubblewrap", lambda: False)
    monkeypatch.setattr(cli, "environment", lambda *args: {"cpu": "test"})
    monkeypatch.setattr(cli, "evaluate", capture)
    flags = ["--mode", mode, "--" + tier, "--output", str(tmp_path / "out"), "--progress", "off"]
    with pytest.raises(SystemExit):
        cli.main(flags)
    assert "--model-name" in capsys.readouterr().err
    flags += ["--model-name", "test", "--model-version", "1", "--method-type", "il"]
    for command, args in ((main, []), (cli.main, flags)):
        with pytest.raises(SystemExit):
            command(args)
        assert "--trusted-local" in capsys.readouterr().err
        command([*args, "--trusted-local"])
        output = capsys.readouterr()
        assert "without a sandbox" in output.err
        if command is main:
            assert json.loads(output.out)["isolation"] == "trusted-local"
        else:
            assert "trusted-local" in output.out and "report.md" in output.out
    for usage, message in (([], "--used-finger-wrench"), (["--used-finger-wrench", "0"], "Tactile delivery")):
        with pytest.raises(SystemExit) as exc:
            cli.main([*flags, "--trusted-local", "--policy-script", __file__, "--finger-wrench", "120", *usage])
        assert exc.value.code == 2 and message in capsys.readouterr().err
