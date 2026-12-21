"""Policy SDK, independent process launch and synthetic checks."""

from pathlib import Path
import json
import os
import sys

import numpy as np
import pytest

from dexjoco2_common.leaderboard import ActionChunk, Observation, Policy
from dexjoco2_common.leaderboard.manifest import manifest
from dexjoco2_common.leaderboard.protocol import ASYNC, reset_message, validate_action
from tools.leaderboard import runtime
from tools.leaderboard.policy import launch_command
from tools.leaderboard.preflight import main, synthetic

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/leaderboard"


@pytest.mark.parametrize(("name", "options", "parts"), [
    ("hold_policy", [], 2),
    ("rgb_policy", [], 2),
    ("action_chunk_policy", [], 1),
    ("async_policy", ["--mode", ASYNC], 4),
    ("tactile_policy", ["--mode", ASYNC, "--deform-map", "120", "--finger-wrench", "60",
                        "--compress-deform"], 2),
    ("tactile_policy", ["--deform-map", "mm", "--finger-wrench"], 2),
])
def test_examples_without_simulator(name, options, parts, capsys):
    main(["--trusted-local", "--policy-script", str(EXAMPLES / (name + ".py")), *options])
    checks = json.loads(capsys.readouterr().out)["checks"]
    assert [check["action_dim"] for check in checks] == [31, 62]
    assert all(check["parts"] == parts and min(check["latency_ms"]) > 0 for check in checks)


def test_observation_and_action_chunk():
    case = next(manifest(ASYNC, tasks=["cabinet_retrieval"]))
    episode = reset_message(case, "test", {"finger_wrench": 120, "deform_map": 30})
    header, buffers = synthetic(episode, 0, 1)
    obs = Observation.decode(episode, header, {s["name"]: data for s, data in zip(header["buffers"], buffers)})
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
    message = model.act(header, {s["name"]: data for s, data in zip(header["buffers"], buffers)})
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
def test_read_only_project_and_sibling_module(tmp_path, capsys):
    project = tmp_path / "model"
    project.mkdir()
    (project / "local_model.py").write_text("from dexjoco2_common.leaderboard.service import Hold as Model")
    (project / "policy.py").write_text("""from pathlib import Path
from dexjoco2_common.leaderboard import serve
from local_model import Model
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
