"""Offline regression tests for Lite conversion, download, training and simulation."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("lerobot", minversion="0.7.1")

import av
import pyarrow.parquet as pq
import torch

from dexjoco2_common.tacmap_image import TACMAP_ENCODING, tacmap_image
from tools.data.download_lite import install, select_files
from tools.training import dexjoco2lerobot as converter
from tools.training.common import policy_contract as contract
from tools.training.common.dataset import PolicyTrainingDataset
from tools.training.common.sim.dexjoco_env import tactile_observation
from tools.training.common.tactile_video import GrayWriter, luma
from tools.training.policies.act_deform.modeling_act_deform import ACTDeform


def test_lossless_full_range(tmp_path):
    image = np.arange(240 * 240, dtype=np.uint8).reshape(240, 240)
    writer = GrayWriter(tmp_path / "gray.mp4", 30)
    for i in range(9):
        writer.write(np.roll(image, i, axis=0))
    writer.finish()
    with av.open(str(writer.path)) as stream:
        decoded = list(stream.decode(video=0))
        assert len(decoded) == 9
        for i, frame in enumerate(decoded):
            np.testing.assert_array_equal(luma(frame), np.roll(image, i, axis=0))
        decoded[0].color_range = 1
        with pytest.raises(ValueError, match="full-range"):
            luma(decoded[0])


def test_simulation_and_normalization():
    raw = np.zeros((2, 5, 240, 240), np.float32)
    raw[0] = np.array([0, .25, .5, 2, 15], np.float32)[:, None, None]
    raw[1, 0, 100, 100] = 10
    original = raw.copy()
    gray = tacmap_image(raw)
    np.testing.assert_array_equal(raw, original)
    np.testing.assert_array_equal(gray[0, :, 0, 0], [0, 50, 100, 150, 255])
    assert 0 < gray[1, 0, 100, 101] < gray[1, 0, 100, 100] < 255
    obs = tactile_observation({"tactile": raw}, ("right", "left"), ("deform_map",), TACMAP_ENCODING)
    np.testing.assert_array_equal(obs["tactile.left.thumb"], gray[1, 0])
    config = SimpleNamespace(tactile_shape=(240, 240), tactile_image_size=(240, 240),
                             tactile_depth_scale_mm=15., tactile_encoding=TACMAP_ENCODING)
    sample = torch.from_numpy(obs["tactile.right.ring"])
    image = ACTDeform.prepare_tactile(SimpleNamespace(config=config), sample, "ring")
    torch.testing.assert_close(image, torch.full((1, 3, 240, 240), 150 / 255))


def _fake_dense(path, shape, dtype):
    if path.name == "timestamp":
        return np.arange(shape[0]) / 30 if shape else np.array(3 / 30)
    array = np.zeros(shape, dtype)
    if path.name == "action":
        array[:, 3::29] = 1
    if path.name == "wrist_pose":
        array[:, :, 3] = 1
    return array


def _fake_inputs(path, metadata, packages):
    assert packages == ["core", "tactile", "rgb_standard"]
    touch = np.zeros((3, 2, 5, 240, 240), np.float32)
    touch[:, 0, 0] = np.array([.25, .5, 2], np.float32)[:, None, None] * int(path.name)
    wrench = np.ones((3, 2, 5, 6), np.float32)
    metadata.update(capture={"episode_id": path.name}, rgb_capture="rgb_standard")
    return converter.source_arrays(touch, wrench, metadata), {k: path / "rgb.mp4" for k in converter.CAMERAS}


def _record(root, number, task="assembly", mode="bimanual"):
    for package in ("core", "tactile", "rgb_standard", "teleop"):
        (root / package / task / str(number)).mkdir(parents=True)
    path = root / "core" / task / str(number)
    (path / "episode.zarr").mkdir()
    sides = {}
    for i, side in enumerate(converter.SIDES):
        base = np.eye(4)
        base[1, 3] = i
        sides[side] = {"world_from_base": base.tolist()}
    pose = "canonical Sharpa wrist, world coordinates"
    names = [f"joint{j}" for j in range(29)]
    metadata = dict(task_name=task, episode_id=str(number), frames=3, data_fps=30, physics_hz=120,
                    hands=converter.SIDES, quaternion_order="wxyz", fingers=contract.FINGERS, operation_mode=mode,
                    action_pose_frame=pose, wrist_frame=pose, robot_frames={"sides": sides},
                    robot_joint_names=dict.fromkeys(sides, names), hand_joint_names=dict.fromkeys(sides, names[:22]),
                    image_shapes=dict.fromkeys(converter.CAMERAS, [64, 64, 3]),
                    tactile=dict(fingers=contract.FINGERS, sides=converter.SIDES, resolution=[240, 240],
                                 tactile_unit="mm", **contract.WRENCH_CONVENTION))
    (path / "metadata.json").write_text(json.dumps(metadata))
    with av.open(str(path / "rgb.mp4"), "w") as out:
        stream = out.add_stream("libx264", rate=30)
        stream.height = stream.width = 64
        for i in range(3):
            frame = av.VideoFrame.from_ndarray(np.full((64, 64, 3), 60 + i, np.uint8), format="rgb24")
            out.mux(stream.encode(frame))
        out.mux(stream.encode())


def test_lite_roundtrip(tmp_path, monkeypatch):
    # Substitute only raw Zarr reads. Exercise real LeRobot writers, MP4 shards and Arrow readers.
    monkeypatch.setattr(converter, "read_dense", _fake_dense)
    monkeypatch.setattr(converter, "public_inputs", _fake_inputs)
    raw, source = tmp_path / "raw", tmp_path / "release"
    for i in (1, 2):
        _record(raw, i)
    root = source / "assembly"
    converter.convert(SimpleNamespace(format="lite", task="assembly", input_root=raw, output=root, rgb_source=None,
                                      instruction=None, max_episodes=None, repo_id=None, parquet_compression="zstd"))
    key = "observation.tactile.right.thumb"
    data = PolicyTrainingDataset("assembly", root, episodes=[1], control_mode="single_right",
                                 tactile_modalities=contract.TACTILE_MODALITIES,
                                 delta_timestamps={key: [-1 / 30, 0, 1 / 30]})
    last, first = data.__getitems__([2, 0])
    np.testing.assert_array_equal(first[key][:, 0, 0], [100, 100, 116])
    assert first[key + "_is_pad"].tolist() == [True, False, False]
    assert last[key + "_is_pad"].tolist() == [False, False, True]
    assert first["observation.finger_wrench.right"].shape == (5, 6)
    assert not any(k.startswith("observation.images.tactile_") for k in first)
    dest = tmp_path / "rgb"
    install(source, dest, "assembly", ["rgb"])
    projected = dest / "assembly"
    assert len(list((projected / "videos").iterdir())) == 3
    columns = pq.ParquetFile(next((projected / "meta/episodes").rglob("*.parquet"))).schema_arrow.names
    assert not any("tactile_" in k for k in columns if k.startswith("videos/"))
    assert len(PolicyTrainingDataset("assembly", projected)) == 6
    with pytest.raises(ValueError, match="TacMap"):
        PolicyTrainingDataset("assembly", projected, tactile_modalities=("deform_map",))
    with pytest.raises(FileExistsError):
        install(source, dest, "assembly", ["rgb"])
    with pytest.raises(ValueError, match="path"):
        select_files({"../escape": "0"}, ["rgb"])
    (root / "meta/info.json").write_text("corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        install(source, tmp_path / "bad", "assembly", ["rgb"])
    assert not (tmp_path / "bad/assembly").exists()


@pytest.mark.parametrize("task,mode,black", [
    ("insert_usb", "single_right", ["wrist_left"]),
    ("cabinet_retrieval", "bimanual", ["wrist_right", "wrist_left"]),
    ("assembly", "bimanual", []),
])
def test_lite_camera_views(tmp_path, monkeypatch, task, mode, black):
    def both(path, metadata, packages):
        arrays, videos = _fake_inputs(path, metadata, packages)
        with av.open(str(path / "randomized.mp4"), "w") as out:
            stream = out.add_stream("libx264", rate=30)
            stream.height = stream.width = 64
            for i in range(3):
                frame = av.VideoFrame.from_ndarray(np.full((64, 64, 3), 200 + i, np.uint8), format="rgb24")
                out.mux(stream.encode(frame))
            out.mux(stream.encode())
        for name in converter.CAMERAS:
            videos["randomized_" + name] = path / "randomized.mp4"
            metadata["image_shapes"]["randomized_" + name] = metadata["image_shapes"][name]
        return arrays, videos

    monkeypatch.setattr(converter, "read_dense", _fake_dense)
    monkeypatch.setattr(converter, "public_inputs", both)
    raw, source = tmp_path / "raw", tmp_path / "release"
    _record(raw, 1, task, mode)
    root = source / task
    converter.convert(SimpleNamespace(format="lite", task=task, input_root=raw, output=root, rgb_source=None,
                                      instruction=None, max_episodes=None, repo_id=None, parquet_compression="zstd"))
    report = json.loads((root / "provenance/conversion_report.json").read_text())
    assert report.get("black_cameras", []) == black + ["randomized_" + c for c in black]
    stats = json.loads((root / "meta/stats.json").read_text())
    for camera in report["camera_map"]:
        key = f"observation.images.{camera}"
        restricted = camera.removeprefix("randomized_") in black
        assert (np.max(stats[key]["max"]) == 0) == restricted
        with av.open(str(next((root / "videos" / key).rglob("*.mp4")))) as video:
            frames = list(video.decode(video=0))
            assert len(frames) == 3
            for frame in frames:
                assert (frame.to_ndarray(format="rgb24").max() == 0) == restricted
    install(source, tmp_path / "rgb", task, ["rgb"])
    subset = json.loads((tmp_path / "rgb" / task / "provenance/conversion_report.json").read_text())
    assert subset.get("black_cameras", []) == black
    view = contract.read_contract(root, "bimanual")
    contract.validate_contract(view)
    assert bool(view.get("inactive_left")) == (mode == "single_right")
    install(source, tmp_path / "random", task, ["randomized"])
    random_root = tmp_path / "random" / task
    assert all("randomized_" in path.name for path in (random_root / "videos").iterdir())
    rgb_only = contract.read_contract(tmp_path / "rgb" / task, "bimanual")
    assert contract.read_contract(random_root, "bimanual")["signature"] == rgb_only["signature"]
    with pytest.raises(ValueError, match="unavailable"):
        PolicyTrainingDataset(task, random_root, rgb_source="standard")
    for source_mode in ("both", "full"):
        with pytest.raises(ValueError, match="unavailable"):
            PolicyTrainingDataset(task, tmp_path / "rgb" / task, rgb_source=source_mode)
    cameras = [f"observation.images.{c}" for c in view["cameras"]]
    windows = {key: [-1 / 30, 0] for key in cameras}
    standard = PolicyTrainingDataset(task, root, delta_timestamps=windows)
    random = PolicyTrainingDataset(task, random_root, delta_timestamps=windows)
    mixed = PolicyTrainingDataset(task, root, rgb_source="both", delta_timestamps=windows)
    assert standard.rgb_source == "standard" and random.rgb_source == "randomized"
    assert random.meta.camera_keys == standard.meta.camera_keys == cameras
    assert random.meta.stats[cameras[0]]["mean"].mean() > standard.meta.stats[cameras[0]]["mean"].mean()
    expected = [standard[1], random[1]]
    assert expected[0][cameras[0]].max() < 100 and expected[1][cameras[0]].min() > 150
    full = PolicyTrainingDataset(task, root, rgb_source="full", delta_timestamps=windows)
    assert len(full) == 2 * len(standard) == 2 * len(mixed)
    assert full.num_episodes == 2 * standard.num_episodes
    for choice, item in enumerate(full.__getitems__([1, len(standard) + 1])):
        assert item["episode_index"] == choice and item["index"] == 1 + choice * len(standard)
        for key in (*cameras, "action", "observation.state"):
            torch.testing.assert_close(item[key], expected[choice][key])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        batch = mixed.__getitems__([1] * 8)
    seen = set()
    for item in batch:
        choice = int(item[cameras[0]].float().mean() > 128)
        seen.add(choice)
        for key in cameras:
            assert item[key].shape == (2, 3, 64, 64)
            torch.testing.assert_close(item[key], expected[choice][key])
    assert seen == {0, 1}
    if mode == "single_right":
        from lerobot.datasets import dataset_reader

        decode = dataset_reader.decode_video_frames

        def visible_only(path, *args, **kwargs):
            assert "wrist_left" not in str(path)
            return decode(path, *args, **kwargs)

        monkeypatch.setattr(dataset_reader, "decode_video_frames", visible_only)
        left = "observation.images.wrist_left"
        finger = "observation.tactile.left.thumb"
        data = PolicyTrainingDataset(task, root, rgb_source="full", tactile_modalities=("deform_map",),
                                     delta_timestamps={left: [-1 / 30, 0], finger: [-1 / 30, 0]})
        sample = data[len(standard)]
        torch.testing.assert_close(sample["observation.tactile.right.thumb"], data[0]["observation.tactile.right.thumb"])
        assert sample["left_arm_is_pad"] and not sample[left].any() and not sample[finger].any()
        assert sample[left].shape == (2, 3, 64, 64) and sample[finger].shape == (2, 240, 240)
        assert not data.tactile_frames[1]._opened


def test_checkpoint_requires_matching_units():
    keys = contract.tactile_keys(["right"])
    policy = SimpleNamespace(type="act_deform", use_tactile=True, tactile_shape=(240, 240),
                             tactile_keys=keys, tactile_encoding="mm")
    tactile = dict(encoding=TACMAP_ENCODING, depth_unit="gray_level", fingers=list(contract.FINGERS))
    control = dict(sides=["right"], tactile=tactile)
    with pytest.raises(ValueError, match="Checkpoint tactile encoding"):
        contract.policy_tactile(policy, control)
    contract.policy_tactile(policy, control, fresh=True)
    assert policy.tactile_encoding == TACMAP_ENCODING
    control["tactile"] = dict(depth_unit="mm", fingers=list(contract.FINGERS))
    with pytest.raises(ValueError, match="Checkpoint tactile encoding"):
        contract.policy_tactile(policy, control)


@pytest.mark.parametrize("modality", ["rgb", "randomized"])
def test_hub_download_filters_before_fetch(tmp_path, monkeypatch, modality):
    import hashlib
    import huggingface_hub

    # Model a local Hub checkout. Never let an unrequested MP4 enter the staging directory.
    files = {
        "meta/info.json": b'{"features": {}}',
        "meta/stats.json": b'{}',
        "provenance/conversion_report.json": b'{"dataset_variant":"lite-v1","passed":true,"task_name":"assembly"}',
        "videos/observation.images.ego/chunk-000/file-000.mp4": b"rgb",
        "videos/observation.images.tactile_left_deform_ring/chunk-000/file-000.mp4": b"gray",
        "videos/observation.images.randomized_ego/chunk-000/file-000.mp4": b"randomized",
    }

    def manifest(filename, local_dir, **kwargs):
        assert filename == "assembly/checksums.json" and kwargs["revision"] == "commit"
        path = local_dir / filename
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({k: hashlib.sha256(v).hexdigest() for k, v in files.items()}))

    def snapshot(allow_patterns, local_dir, **kwargs):
        assert kwargs["revision"] == "commit"
        assert len(allow_patterns) == 4
        for name in allow_patterns:
            if name.endswith(".mp4"):
                assert files[name.removeprefix("assembly/")] == modality.encode()
            path = local_dir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(files[name.removeprefix("assembly/")])

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", manifest)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    install("owner/lite", tmp_path, "assembly", [modality], revision="commit")
    assert [p.read_bytes() for p in tmp_path.rglob("*.mp4")] == [modality.encode()]


def test_standalone_randomized_rgb():
    from tools.data.download_lite import primary_group

    packages = ["core", "rgb_randomized", "tactile"]
    primary = primary_group({"source_packages": packages})
    manifest = {"videos/observation.images.ego/chunk-000/file-000.mp4": "checksum"}
    assert select_files(manifest, ["randomized"], primary=primary) == manifest
    features = {"observation.images.ego": {"dtype": "video", "shape": [3, 64, 64]}}
    view = contract.camera_view(features, ["right"], "cabinet_retrieval", packages=packages)
    assert view["rgb_streams"] == {"randomized": ""}


def test_resume_rgb_source(tmp_path):
    from tools.training.common.trainer import training_rgb

    cfg = SimpleNamespace(resume=True, checkpoint_path=tmp_path)
    data = {"rgb_streams": {"standard": "", "randomized": "randomized_"}}
    assert training_rgb(cfg, data, None) == "standard"
    state = tmp_path / "training_state"
    state.mkdir()
    (state / "rgb_source.txt").write_text("both\n")
    assert training_rgb(cfg, data, None) == "both"
    with pytest.raises(ValueError, match="Cannot change"):
        training_rgb(cfg, data, "standard")


def test_inactive_arm_mask_and_gradient():
    from lerobot.lerobot_types import TransitionKey as K
    from tools.training.common.arm_mask import ArmMask, for_task, per_sample

    state = torch.ones(2, 2, 62)
    touch = torch.ones(2, 240, 240)
    obs = {"observation.state": state, "observation.tactile.left.index": touch,
           "observation.finger_wrench.left": torch.ones(2, 5, 6)}
    comp = {"left_arm_is_pad": torch.tensor([True, False]),
            "action_is_pad": torch.tensor([[False, True], [False, False]])}
    mask = ArmMask(None, ["insert_usb"], False)
    result = mask({K.OBSERVATION: obs, K.ACTION: torch.ones(2, 2, 62), K.COMPLEMENTARY_DATA: comp})
    active = result[K.OBSERVATION]
    assert active["observation.state"][0, :, :31].all() and not active["observation.state"][0, :, 31:].any()
    assert active["observation.state"][1].all() and state.all()
    assert not active["observation.tactile.left.index"][0].any() and touch.all()
    assert not active["observation.finger_wrench.left"][0].any()
    assert not result[K.ACTION][0, :, 31:].any() and result[K.ACTION][1].all()
    error = torch.ones(2, 2, 62, requires_grad=True)
    loss = per_sample(error, result[K.COMPLEMENTARY_DATA])
    torch.testing.assert_close(loss, torch.ones(2))
    loss.sum().backward()
    assert not error.grad[0, :, 31:].any() and not error.grad[0, 1].any()
    assert error.grad[0, 0, :31].all() and error.grad[1].all()
    torch.testing.assert_close(error.grad.sum((1, 2)), torch.ones(2))

    # Evaluation binds by task ID even if two tasks share the same instruction.
    pre = SimpleNamespace(steps=[mask])
    for task in ("insert_usb", "assembly", "cabinet_retrieval"):
        step = for_task(pre, task).steps[0]
        live = step({K.OBSERVATION: obs, K.COMPLEMENTARY_DATA: {"task": ["same", "same"]}})
        assert live[K.OBSERVATION]["observation.state"][:, :, 31:].any().item() == (task != "insert_usb")
    assert mask.right_only is None


def test_groot_padded_action_mask():
    from lerobot.lerobot_types import TransitionKey as K
    from tools.training.common.arm_mask import ArmMask

    valid = torch.zeros(2, 4, 132)
    valid[:, :3, :62] = 1
    result = ArmMask(None, ["insert_usb"], False)({
        K.OBSERVATION: {"state": torch.ones(2, 1, 132)},
        K.ACTION: valid.clone(),
        K.COMPLEMENTARY_DATA: {"action_mask": valid, "left_arm_is_pad": [True, False]},
    })
    mask = result[K.COMPLEMENTARY_DATA]["action_mask"]
    assert mask[0].sum() == 3 * 31 and mask[1].sum() == 3 * 62
    assert not result[K.OBSERVATION]["state"][0, :, 31:].any()
    assert not mask[:, 3:].any()
    torch.testing.assert_close(result[K.ACTION], mask)
