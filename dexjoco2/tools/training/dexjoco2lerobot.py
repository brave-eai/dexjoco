"""Convert DexJoCo2 episodes to Lite LeRobot v3 or legacy float32 Parquet."""
import argparse
from contextlib import ExitStack
import gc
import hashlib
import importlib.metadata
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import zarr

from src.dexjoco2.data.timing import SENSOR_CLOCKS, validate_sensor_timing
from src.dexjoco2.sensors.tacmap_image import TACMAP_ENCODING, tacmap_image
from tools.data.public_dataset.assemble_tactile import check_dense_array
from tools.training.common.lerobot_compat import conversion_writers
from tools.training.common.policy_contract import (
    HAND_FIRST, MIDPOINT_FRAME, TACTILE_MODALITIES, TACTILE_PREFIXES, TACTILE_SHAPE, WRENCH_SHAPE,
    black_cameras, tactile_metadata, tactile_video_key, validate_tactile_metadata, wrist_names,
)
from tools.training.common.transforms import pose_to_rotation6d, transform_wrist6d, world_from_midpoint

CAMERAS = ("ego", "wrist_right", "wrist_left")
SIDES = ("right", "left")
RGB_PACKAGES = ("rgb_standard", "rgb_randomized")
TELEOP = "observation.teleop."


def episode_midpoint(metadata):
    try:
        sides = metadata["robot_frames"]["sides"]
        return world_from_midpoint(sides["right"]["world_from_base"], sides["left"]["world_from_base"])
    except KeyError as exc:
        raise ValueError(f"Missing bilateral base calibration: {exc}") from exc


def policy_arrays(raw_action, raw_joints, wrist_pose, metadata):
    """Encode state and action as right hand/wrist, then left hand/wrist in midpoint FLU."""
    n = len(raw_action)
    if raw_action.shape != (n, 58) or raw_joints.shape != (n, 2, 29) or wrist_pose.shape != (n, 2, 7):
        raise ValueError("Expected action (T,58), joints (T,2,29), wrist_pose (T,2,7)")
    if not all(np.isfinite(a).all() for a in (raw_action, raw_joints, wrist_pose)):
        raise ValueError("Nonfinite action, joint position or wrist pose")
    actions = raw_action.reshape(n, 2, 29)
    for quats in (actions[:, :, 3:7], wrist_pose[:, :, 3:7]):
        if not np.allclose(np.linalg.norm(quats, axis=-1), 1, atol=1e-6, rtol=0):
            raise ValueError("Invalid action or measured wrist quaternion")
    frame = episode_midpoint(metadata)
    states, targets, names = [], [], []
    for side in SIDES:
        i = SIDES.index(side)
        robot_names = metadata["robot_joint_names"][side]
        hand_names = metadata["hand_joint_names"][side]
        if (len(robot_names) != 29 or len(set(robot_names)) != 29
                or len(hand_names) != 22 or len(set(hand_names)) != 22
                or not set(hand_names).issubset(robot_names)):
            raise ValueError(f"Invalid robot/hand joint names for {side}")
        # Resolve measured hand slots by name, never assume articulation DOF order.
        measured_hand = raw_joints[:, i, [robot_names.index(name) for name in hand_names]]
        measured_pose = transform_wrist6d(pose_to_rotation6d(wrist_pose[:, i]), frame)
        target_pose = transform_wrist6d(pose_to_rotation6d(actions[:, i, :7]), frame)
        states.extend((measured_hand, measured_pose))
        targets.extend((actions[:, i, 7:], target_pose))
        names.extend(f"{side}.{name}" for name in hand_names)
        names.extend(wrist_names(side))
    state = np.concatenate(states, axis=-1).astype(np.float32)
    action = np.concatenate(targets, axis=-1).astype(np.float32)
    if not np.isfinite(state).all() or not np.isfinite(action).all():
        raise ValueError("Policy values overflow float32")
    features = {
        "observation.state": {"dtype": "float32", "shape": (state.shape[1],), "names": names.copy()},
        "action": {"dtype": "float32", "shape": (action.shape[1],), "names": names.copy()},
    }
    return action, state, features


class SensorSlice:
    """A named, lazy side/finger slice of a source Zarr array."""

    def __init__(self, name, node, selection: tuple[int, ...]):
        self.node = node
        self.selection = selection
        self.shape = (node.shape[0], *node.shape[1 + len(selection):])
        self.dtype = node.dtype
        self.path = name


def source_arrays(touch, wrench, metadata):
    fingers = metadata["fingers"]
    if len(fingers) != 5 or set(fingers) != {"thumb", "index", "middle", "ring", "pinky"}:
        raise ValueError(f"Invalid finger order: {fingers}")
    sensor = metadata["tactile"] if touch is not None else metadata["contacts"]["conventions"]
    modalities = TACTILE_MODALITIES if touch is not None else ("finger_wrench",)
    validate_tactile_metadata(tactile_metadata(sensor), modalities)
    if list(sensor["fingers"]) != fingers or list(sensor["sides"]) != list(SIDES):
        raise ValueError("Tactile side/finger order disagrees with episode metadata")
    if touch is not None:
        if (sensor["resolution"] != [240, 240] or touch.dtype != np.float32
                or touch.shape != (metadata["frames"], 2, 5, 240, 240)):
            raise ValueError(f"Invalid tactile array: {touch.shape}, {touch.dtype}")
    if wrench.dtype != np.float32:
        raise ValueError("Expected float32 finger_wrench")
    if wrench.shape != (metadata["frames"], 2, 5, 6):
        raise ValueError(f"Invalid finger_wrench shape: {wrench.shape}")
    arrays = {}
    for side_index, side in enumerate(SIDES):
        if touch is not None:
            for finger_index, finger in enumerate(fingers):
                key = f"observation.tactile.{side}.{finger}"
                arrays[key] = SensorSlice("tactile", touch, (side_index, finger_index))
        arrays[f"observation.finger_wrench.{side}"] = SensorSlice("finger_wrench", wrench, (side_index,))
    return arrays


def raw_feature(node):
    return {"dtype": str(node.dtype), "shape": node.shape[1:], "names": None}


def raw_frame(node, index, cache=None):
    if cache is None:
        cache = {}
    if node.path not in cache:
        cache[node.path] = np.asarray(node.node[index])
    value = cache[node.path][node.selection]
    if node.path.startswith(TELEOP):
        return value  # Missing poses are NaN and checked against validity at load time.
    if not np.isfinite(value).all():
        raise ValueError(f"Nonfinite sensor value: {node.path}, frame {index}")
    if node.path == "tactile" and value.min() < 0:
        raise ValueError(f"Negative tactile value: {node.path}, frame {index}")
    return value


def tactile_arrow_from_dict(mapping, features=None, **kwargs):
    """Write numeric Array2D sensor columns without Python scalar-list expansion."""
    import datasets
    import pyarrow as pa

    from_dict = datasets.Dataset.from_dict
    keys = [key for key in mapping if key.startswith(("observation.tactile.", "observation.finger_wrench."))]
    if not keys or features is None:
        return from_dict(mapping, features=features, **kwargs)
    other_features = datasets.Features({name: feature for name, feature in features.items() if name not in keys})
    dataset = from_dict({name: value for name, value in mapping.items() if name not in keys},
                        features=other_features, **kwargs)
    for key in keys:
        data = np.asarray(mapping[key])
        arrow_type = features.arrow_schema.field(key).type
        if data.ndim != 3 or tuple(data.shape[1:]) != tuple(features[key].shape):
            raise ValueError(f"Unexpected sensor shape for {key}: {data.shape}")
        n, height, width = data.shape
        storage_type = arrow_type.storage_type
        scalars = pa.array(data.reshape(-1), type=storage_type.value_type.value_type)
        rows = pa.ListArray.from_arrays(np.arange(n * height + 1, dtype=np.int32) * width, scalars)
        storage = pa.ListArray.from_arrays(np.arange(n + 1, dtype=np.int32) * height, rows)
        array = pa.ExtensionArray.from_storage(arrow_type, storage)
        dataset = dataset.add_column(key, array, feature=features[key])
    return dataset.select_columns(list(features))


def episode_stats(episode_data, features):
    """Keep exact fingertip wrench statistics and skip raw depth maps and teleop poses."""
    from lerobot.datasets.compute_stats import compute_episode_stats, DEFAULT_QUANTILES

    # ACT-Deform uses a fixed scale per encoding. Missing teleop poses can contain NaNs.
    ordinary = {k: v for k, v in episode_data.items() if not k.startswith((*TACTILE_PREFIXES, TELEOP))}
    stats = compute_episode_stats(ordinary, {k: features[k] for k in ordinary})
    for key, source in episode_data.items():
        if not key.startswith("observation.finger_wrench."):
            continue
        data = np.asarray(source, dtype=np.float64)
        stats[key] = dict(min=data.min(0), max=data.max(0), mean=data.mean(0),
                          std=data.std(0), count=np.array([len(data)]))
        for q, value in zip(DEFAULT_QUANTILES, np.quantile(data, DEFAULT_QUANTILES, axis=0)):
            stats[key][f"q{int(q * 100):02d}"] = value
    return stats


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def list_candidates(input_root, task_name):
    candidates, skipped = [], []
    for path in sorted(p for p in input_root.iterdir() if p.is_dir()):
        metadata_path = path / "metadata.json"
        if not metadata_path.is_file():
            skipped.append({"path": str(path), "reason": "metadata.json missing"})
            continue
        metadata = json.loads(metadata_path.read_text())
        if metadata.get("task_name") != task_name:
            skipped.append({
                "path": str(path), "reason": "task_name mismatch",
                "found": metadata.get("task_name"), "expected": task_name,
            })
            continue
        candidates.append(path)
    return candidates, skipped


def dense_array(path, shape, dtype):
    check_dense_array(path, shape, dtype)
    return zarr.open_array(str(path), mode="r")


def read_dense(path, shape, dtype):
    """Read a low-dimensional array, retaining its path on codec failures."""
    node = dense_array(path, shape, dtype)
    try:
        return node[:] if shape else node[()]
    except Exception as exc:
        raise ValueError(f"Unreadable Zarr array: {path}: {exc}") from exc


def public_sensor(path, feature, frames):
    return dense_array(path, (frames, *feature["shape"]), feature["dtype"])


def read_capture(rgb, metadata):
    capture = json.loads((rgb / "capture.json").read_text())
    # Each replay has its own ID. Both must refer to the same demonstration.
    if (capture["source_episode_id"] != metadata["episode_id"]
            or capture["root_episode_id"] != metadata["root_episode_id"]
            or capture.get("source_frames", metadata["frames"]) != metadata["frames"]
            or any(capture[key] != metadata[key] for key in ("task_name", "frames", "data_fps", "physics_hz"))):
        raise ValueError(f"{rgb}: inconsistent replay source or timing")
    return capture


def public_packages(root, task, candidates, rgb_source, *, lite=False):
    """Choose one schema for the task before opening the output dataset."""
    expected = {p.name for p in candidates}
    selected = ["core"]
    for package in ("tactile", "teleop", *RGB_PACKAGES):
        if lite and package == "teleop":
            continue
        rgb = package in RGB_PACKAGES
        if rgb and rgb_source and rgb_source not in ("both", package):
            continue
        folder = root / package / task
        present = {p.name for p in folder.iterdir() if p.is_dir()} if folder.exists() else set()
        if not present and not (rgb and rgb_source):
            continue
        missing = expected - present
        if missing:
            raise ValueError(f"{folder}: missing {len(missing)} episodes, including {min(missing)}")
        selected.append(package)
    return selected


def read_package(path, metadata):
    item = json.loads(path.read_text())
    for key in ("task_name", "frames", "data_fps", "episode_id"):
        if item.get(key) != metadata[key]:
            raise ValueError(f"{path}: mismatched {key}")
    return item


def teleop_arrays(folder, metadata):
    inputs = read_package(folder / "inputs.json", metadata)
    if inputs["operation_mode"] != metadata["operation_mode"]:
        raise ValueError(f"{folder}: mismatched teleop operation mode")
    metadata["teleop_inputs"] = inputs
    arrays = {}
    for name, shape, dtype in (("glove_node_pose", (2, 25, 7), np.float64),
                               ("glove_node_pose_valid", (2,), np.bool_),
                               ("vive_pose", (2, 4, 4), np.float64)):
        node = public_sensor(folder / "inputs.zarr" / name, inputs["features"][name], metadata["frames"])
        if node.shape[1:] != shape or node.dtype != dtype:
            raise ValueError(f"{folder}: invalid {name} shape or dtype")
        arrays[name] = node[:]
    for name in ("glove_node_pose", "vive_pose"):
        poses = arrays[name]
        valid = np.isfinite(poses).all(axis=(-1, -2))
        if not (valid | np.isnan(poses).all(axis=(-1, -2))).all():
            raise ValueError(f"{folder}: invalid {name} values")
        if name == "glove_node_pose" and not np.array_equal(valid, arrays["glove_node_pose_valid"]):
            raise ValueError(f"{folder}: glove validity disagrees with poses")
    return {TELEOP + name: SensorSlice(TELEOP + name, values, ()) for name, values in arrays.items()}


def public_inputs(path, metadata, packages):
    """Join only the packages selected for this task by demonstration UUID."""
    root = path.parents[2]
    relative = path.relative_to(root / "core")
    if path.name != metadata["episode_id"]:
        raise ValueError(f"{path}: directory does not match episode_id")
    contacts = read_package(path / "contacts.json", metadata)
    metadata["contacts"] = contacts
    wrench = public_sensor(path / "contacts.zarr" / "finger_wrench",
                           contacts["features"]["finger_wrench"], metadata["frames"])
    touch = None
    if "tactile" in packages:
        tactile = root / "tactile" / relative
        maps = read_package(tactile / "maps.json", metadata)
        for key in ("sides", "fingers", "wrench_components", "wrench_units", "wrench_frame", "wrench_origin"):
            if contacts["conventions"][key] != maps["tactile"][key]:
                raise ValueError(f"{path}: mismatched contact convention {key}")
        if maps["features"]["tactile"]["units"] != "mm":
            raise ValueError(f"{tactile}: expected tactile depth in mm")
        metadata["tactile"] = maps["tactile"]
        metadata["features"].update(maps["features"])
        metadata["quality"].update(maps["quality"])
        touch = public_sensor(tactile / "maps.zarr", maps["features"]["tactile"], metadata["frames"])
    arrays = source_arrays(touch, wrench, metadata)
    if "teleop" in packages:
        arrays.update(teleop_arrays(root / "teleop" / relative, metadata))

    sources = [name for name in RGB_PACKAGES if name in packages]
    if not sources:
        return arrays, {}
    rgb_source = "both" if len(sources) == 2 else sources[0]
    rgb = root / sources[0] / relative
    capture = read_capture(rgb, metadata)
    metadata["rgb_capture"] = rgb_source
    metadata["capture"] = capture
    for key in ("camera_configuration", "camera_paths", "camera_pose_convention",
                "camera_config_source", "camera_resize", "task_camera_resolution", "video_timebase",
                "video_encoding", "replay_validation", "replay_differences", "replay_randomization"):
        if key in capture:
            metadata[key] = capture[key]
    metadata["image_shapes"] = dict(capture["image_shapes"])
    videos = {camera: rgb / "videos" / f"{camera}.mp4" for camera in CAMERAS}
    if rgb_source == "both":
        randomized = root / "rgb_randomized" / relative
        extra = read_capture(randomized, metadata)
        if extra["episode_id"] == capture["episode_id"]:
            raise ValueError(f"{randomized}: expected a distinct randomized replay")
        metadata["randomized_capture"] = extra
        for camera in CAMERAS:
            key = f"randomized_{camera}"
            metadata["image_shapes"][key] = extra["image_shapes"][camera]
            videos[key] = randomized / "videos" / f"{camera}.mp4"
    return arrays, videos


def load_episode(path, task_name, packages=None, *, lite=False):
    metadata = json.loads((path / "metadata.json").read_text())
    required = ("frames", "data_fps", "physics_hz", "hands", "quaternion_order",
                "action_pose_frame", "wrist_frame", "operation_mode", "robot_joint_names", "hand_joint_names", "image_shapes")
    missing = [key for key in required if key not in metadata]
    if missing:
        raise ValueError(f"{path}: missing metadata fields: {missing}")
    if metadata["task_name"] != task_name:
        raise ValueError(f"{path}: task name changed while converting")
    if metadata["hands"] != list(SIDES) or metadata["quaternion_order"] != "wxyz":
        raise ValueError(f"{path}: unsupported hand order or quaternion convention")
    for key in ("action_pose_frame", "wrist_frame"):
        if metadata[key] != "canonical Sharpa wrist, world coordinates":
            raise ValueError(f"{path}: unsupported {key}: {metadata[key]!r}")
    n, fps_value = metadata["frames"], metadata["data_fps"]
    if (not isinstance(n, int) or n < 1 or not isinstance(fps_value, (int, float))
            or not np.isfinite(fps_value) or fps_value <= 0 or not float(fps_value).is_integer()):
        raise ValueError(f"{path}: invalid frame count or fps")
    fps = int(fps_value)
    physics_hz = float(metadata["physics_hz"])
    if not np.isfinite(physics_hz) or physics_hz <= 0:
        raise ValueError(f"{path}: invalid physics_hz")

    zarr_path = path / "episode.zarr"
    if not zarr_path.is_dir():
        raise ValueError(f"{path}: episode.zarr missing")
    raw_action = read_dense(zarr_path / "data/action", (n, 58), "float64")
    observations = zarr_path / "data/observation"
    raw_state = read_dense(observations / "robot_joint_position", (n, 2, 29), "float32")
    wrist_pose = read_dense(observations / "wrist_pose", (n, 2, 7), "float32")
    action, state, features = policy_arrays(raw_action, raw_state, wrist_pose, metadata)
    if packages:
        arrays, videos = public_inputs(path, metadata, packages)
    else:
        if not metadata.get("tactile"):
            raise ValueError(f"{path}: missing tactile metadata")
        touch = dense_array(observations / "tactile", (n, 2, 5, *TACTILE_SHAPE), "float32")
        wrench = dense_array(observations / "finger_wrench", (n, 2, *WRENCH_SHAPE), "float32")
        videos = {camera: path / "videos" / f"{camera}.mp4" for camera in CAMERAS}
        arrays = source_arrays(touch, wrench, metadata)
    if lite:
        clock_root = path / "contacts.zarr" if packages else observations
        sim_time = read_dense(observations / "sim_time", (n,), "float64")
        clocks = {name: read_dense(clock_root / name, (n,), "float64") for name in SENSOR_CLOCKS}
        validate_sensor_timing(dict(sim_time=sim_time, **clocks), metadata)
        metadata["first_sim_time"] = float(sim_time[0])
        fresh = read_dense(clock_root / "contact_report_fresh", (n, 2, 5), "bool")
        for name, values in dict(clocks, contact_report_fresh=fresh).items():
            arrays[f"observation.{name}"] = SensorSlice(name, values.reshape(n, -1), ())
    for key, node in arrays.items():
        if lite and node.path == "tactile":
            # The standard reader exposes three identical channels. The stored signal is Y.
            features[tactile_video_key(key)] = dict(dtype="video", shape=(3, *TACTILE_SHAPE),
                                                    names=["channels", "height", "width"])
        else:
            features[key] = raw_feature(node)

    timestamps = read_dense(zarr_path / "data/timestamp", (n,), "float64")
    if timestamps.shape != (n,) or not np.allclose(timestamps, np.arange(n) / fps, atol=1e-8, rtol=0):
        raise ValueError(f"{path}: timestamp grid does not match declared fps")
    final_timestamp = read_dense(zarr_path / "final_observation/timestamp", (), "float64")
    durations = np.diff(np.r_[timestamps, final_timestamp])
    counts = np.rint(durations * physics_hz)
    if (not np.isfinite(durations).all() or np.any(durations <= 0)
            or not np.allclose(durations * physics_hz, counts, atol=1e-6, rtol=0)
            or np.any(durations > 1 / fps + 1e-8)):
        raise ValueError(f"{path}: invalid action durations")

    image_shapes = metadata["image_shapes"]
    for camera, video in videos.items():
        if camera not in image_shapes or len(image_shapes[camera]) != 3:
            raise ValueError(f"{path}: missing image shape for {camera}")
        h, w, c = image_shapes[camera]
        if h <= 0 or w <= 0 or c != 3:
            raise ValueError(f"{path}: invalid RGB image shape for {camera}")
        if not video.is_file():
            raise ValueError(f"Missing video: {video}")
        features[f"observation.images.{camera}"] = {
            "dtype": "video", "shape": (3, h, w), "names": ["channels", "height", "width"]}

    tactile_audit = {"all_frames_checked": n, "min_mm": None, "max_mm": None,
                     "declared_max_depth_mm": metadata["tactile"].get("max_depth_mm"),
                     "included_in_lerobot_features": True} if metadata.get("tactile") else None
    return metadata, arrays, action, state, timestamps, durations, features, tactile_audit, videos


def add_conversion_options(parser):
    parser.add_argument("--format", choices=("lite", "legacy"), default="lite",
                        help="Lite uses full-range TacMap videos and excludes teleop. Legacy keeps float32 maps.")
    parser.add_argument("--max-episodes", type=int, help="Convert only the first N episodes per task for validation")
    parser.add_argument("--rgb-source", choices=("standard", "randomized", "both", *RGB_PACKAGES),
                        help="Choose standard, randomized or both RGB packages. Lite defaults to standard.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_conversion_options(parser)
    parser.add_argument("--input-root", type=Path, required=True,
                        help="Lite requires core, tactile and RGB in an extracted public dataset. "
                             "Also accepts a legacy directory of complete episodes.")
    parser.add_argument("--output", type=Path, required=True, help="New LeRobot dataset directory")
    parser.add_argument("--task", required=True, help="Task name matched against metadata.json task_name")
    parser.add_argument("--instruction", help="Task text, defaults to the Lite task instruction if available, otherwise --task")
    parser.add_argument("--repo-id", help="Optional LeRobot repo id; defaults to local/<task>")
    parser.add_argument("--parquet-compression", choices=("zstd", "snappy"), default="zstd",
                        help="Lossless Parquet codec; defaults to Zstd level 3")
    args = parser.parse_args()
    import torch

    torch.set_num_threads(2)
    convert(args)


def convert(args):
    """Write and validate one dataset using the scoped Parquet codec."""
    source, output = args.input_root.resolve(), args.output.absolute()
    if not source.is_dir():
        raise NotADirectoryError(source)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    lite = args.format == "lite"
    if args.max_episodes is not None and args.max_episodes < 1:
        raise ValueError("--max-episodes must be positive")
    packages = None
    if (source / "core").is_dir():
        if args.task != Path(args.task).name or args.task in ("", ".."):
            raise ValueError("--task must be a task name")
        task_dir = source / "core" / args.task
        candidates = sorted(p for p in task_dir.iterdir() if p.is_dir())[:args.max_episodes]
        rgb = args.rgb_source or ("rgb_standard" if lite else None)
        if rgb in ("standard", "randomized"):
            rgb = f"rgb_{rgb}"
        packages = public_packages(source, args.task, candidates, rgb, lite=lite)
        if lite and "tactile" not in packages:
            raise ValueError("Lite requires the tactile package. Use --format legacy for core-only conversion.")
        print(f"Selected packages for {args.task}: {', '.join(packages)}", flush=True)
        skipped = []
    else:
        if args.rgb_source:
            raise ValueError("--rgb-source requires a public dataset root containing core/")
        candidates, skipped = list_candidates(source, args.task)
        candidates = candidates[:args.max_episodes]
    if not candidates:
        raise ValueError(f"No episode folders for task {args.task!r}; skipped {len(skipped)} folders")

    # Keep incomplete conversions out of the requested dataset path, even on a late failure.
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".conversion-", dir=output.parent) as tmp:
        staged = Path(tmp) / "dataset"
        with ExitStack() as cleanup:
            total_frames = write_and_validate(args, source, staged, candidates, packages, skipped, cleanup)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        staged.rename(output)
    print(json.dumps({"passed": True, "output": str(output), "episodes": len(candidates),
                      "frames": total_frames, "skipped": len(skipped)}, ensure_ascii=False), flush=True)


def write_and_validate(args, source, output, candidates, packages, skipped, cleanup):
    """Write to a staging directory and verify the result through the LeRobot reader."""
    import av
    import datasets
    import pyarrow as pa
    from lerobot.configs import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    repo_id = args.repo_id or f"local/{args.task}"
    lite = args.format == "lite"
    task_text = args.instruction or args.task
    tasks_path = source / "metadata/tasks.json"
    if lite and not args.instruction and packages and tasks_path.is_file():
        tasks = json.loads(tasks_path.read_text())
        task_text = next(row["instruction"] for row in tasks if row["task"] == args.task)
    first = load_episode(candidates[0], args.task, packages, lite=lite)
    m0, _, _, _, _, _, features, _, first_videos = first
    masked = black_cameras(args.task, m0["operation_mode"], first_videos) if lite else []
    fps = int(m0["data_fps"])
    action_pose_frame = m0["action_pose_frame"]
    dataset = LeRobotDataset.create(
        repo_id=repo_id, root=output, fps=fps, features=features,
        robot_type="panda_sharpa", use_videos=bool(first_videos), video_backend="pyav",
        rgb_encoder=RGBEncoderConfig(vcodec="libsvtav1", crf=30, g=16 if lite else 2),
        streaming_encoding=bool(first_videos), encoder_threads=2, encoder_drop_on_full=False,
    )
    cleanup.callback(dataset.writer.cancel_pending_videos)
    provenance = output / "provenance"
    gray_keys = [tactile_video_key(k) for k in first[1] if k.startswith("observation.tactile.")]
    if lite:
        from tools.training.common.tactile_video import MixedEncoder, update_encoding_info, validate_shards
        encoder = MixedEncoder(dataset.writer._streaming_encoder, fps, gray_keys)
        dataset.writer._streaming_encoder = encoder
    (provenance / "source_metadata").mkdir(parents=True)
    records, total_frames = [], 0
    for episode_index, path in enumerate(candidates):
        loaded = first if episode_index == 0 else load_episode(path, args.task, packages, lite=lite)
        metadata, arrays, action, state, timestamps, durations, episode_features, tactile_audit, videos = loaded
        if lite and metadata["operation_mode"] != m0["operation_mode"]:
            raise ValueError(f"{path}: operation mode differs from the first episode")
        if (metadata["data_fps"] != fps or episode_features != features
                or metadata["action_pose_frame"] != action_pose_frame):
            raise ValueError(f"{path}: feature schema, fps, or action pose frame differs from the first episode")
        source_start = 0
        frame_count = metadata["frames"] - source_start
        tactile_min, tactile_max = np.inf, -np.inf
        warnings = []
        if not metadata.get("success"):
            warnings.append("Source episode is unsuccessful; review before behavior-cloning training")
        if durations[-1] < 1 / fps - 1e-8:
            warnings.append("Short final action is not represented by fixed-fps training")
        for key in ("configuration_differences", "replay_differences", "source_diagnostic_warnings"):
            if metadata.get(key):
                warnings.append({key: metadata[key]})
        if videos and not metadata.get("replay_validation", {}).get("passed"):
            warnings.append("Replay validation absent or not passed")

        with ExitStack() as stack:
            containers = {camera: stack.enter_context(av.open(str(video))) for camera, video in videos.items()}
            streams = {camera: iter(container.decode(video=0)) for camera, container in containers.items()}
            for i in range(metadata["frames"]):
                sensor_cache = {}
                frame = {key: raw_frame(node, i, sensor_cache) for key, node in arrays.items()}
                if tactile_audit is not None:
                    touch = sensor_cache["tactile"]
                    tactile_min = min(tactile_min, float(touch.min()))
                    tactile_max = max(tactile_max, float(touch.max()))
                    if lite:
                        if tactile_max > 15.0001:
                            raise ValueError(f"{path}: depth exceeds 15 mm at frame {i}")
                        images = tacmap_image(touch).reshape(-1, *TACTILE_SHAPE)
                        for key, image in zip(gray_keys, images, strict=True):
                            frame[key] = np.broadcast_to(image[..., None], (*TACTILE_SHAPE, 3))
                        for key in arrays:
                            if key.startswith("observation.tactile."):
                                del frame[key]
                frame.update({"observation.state": state[i], "action": action[i], "task": task_text})
                for camera, stream in streams.items():
                    video_frame = next(stream, None)
                    if (video_frame is None or video_frame.pts is None
                            or abs(float(video_frame.pts * video_frame.time_base) - i / fps) > 1e-4):
                        raise ValueError(f"{path}: invalid video frame/time for {camera}:{i}")
                    pixels = video_frame.to_ndarray(format="rgb24")
                    if pixels.shape != tuple(metadata["image_shapes"][camera]):
                        raise ValueError(f"{path}: invalid image shape for {camera}:{i}")
                    # Validate the original stream, then redact before encoding and computing statistics.
                    frame[f"observation.images.{camera}"] = np.zeros_like(pixels) if camera in masked else pixels
                if i >= source_start:
                    dataset.add_frame(frame)
            if any(next(stream, None) is not None for stream in streams.values()):
                raise ValueError(f"{path}: source video contains extra frames")
        if tactile_audit is not None:
            tactile_audit.update(min_mm=tactile_min, max_mm=tactile_max)
        with conversion_writers(args.parquet_compression, tactile_arrow_from_dict, episode_stats):
            dataset.save_episode()
        if lite and episode_index == 0:
            update_encoding_info(dataset.meta, gray_keys)
        snapshot = provenance / "source_metadata" / f"episode_{episode_index:06d}.json"
        if lite:
            fields = ("task_name", "episode_id", "root_episode_id", "frames", "data_fps", "physics_hz",
                      "success", "end_reason", "success_sim_time", "first_sim_time", "operation_mode", "robot_frames",
                      "camera_configuration", "tactile", "hands", "fingers", "robot_joint_names", "hand_joint_names")
            compact = {k: metadata[k] for k in fields if k in metadata}
            if "randomized_capture" in metadata:
                compact["randomized_camera_configuration"] = metadata["randomized_capture"]["camera_configuration"]
            snapshot.write_text(json.dumps(compact, ensure_ascii=False) + "\n")
        elif packages:
            snapshot.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
        else:
            snapshot.write_bytes((path / "metadata.json").read_bytes())
        records.append({
            "episode_index": episode_index, "source": str(path), "frames": frame_count,
            "source_array_shapes": {key: list(node.shape[1:]) for key, node in arrays.items()},
            "source_frames": metadata["frames"], "source_start_frame": source_start,
            "dataset_from_index": total_frames, "dataset_to_index": total_frames + frame_count,
            "task_name": metadata["task_name"], "episode_id": metadata.get("episode_id"),
            "source_action_pose_frame": metadata["action_pose_frame"],
            "action_pose_frame": MIDPOINT_FRAME, "world_from_midpoint": episode_midpoint(metadata).tolist(),
            "root_episode_id": metadata.get("root_episode_id"),
            "source_metadata_sha256": sha256(snapshot),
            "source_video_sha256": {camera: sha256(video) for camera, video in videos.items()},
            "tactile": tactile_audit, "warnings": warnings,
        })
        if lite:
            records[-1]["gray_sha256"] = encoder.hashes
        if packages:
            records[-1]["source_core_metadata_sha256"] = sha256(path / "metadata.json")
            records[-1]["rgb_source"] = metadata["rgb_capture"] if videos else None
            if videos:
                records[-1]["replay_id"] = metadata["capture"]["episode_id"]
            if "randomized_capture" in metadata:
                records[-1]["randomized_replay_id"] = metadata["randomized_capture"]["episode_id"]
        total_frames += frame_count
        (output / "conversion_progress.json").write_text(json.dumps({
            "completed_episodes": len(records), "total_episodes": len(candidates),
            "frames": total_frames,
        }, indent=2) + "\n")
        print(json.dumps({"converted": str(path), "frames": metadata["frames"]}), flush=True)
    with conversion_writers(args.parquet_compression, tactile_arrow_from_dict, episode_stats):
        dataset.finalize()
    cleanup.pop_all()  # finalize has already closed all encoders.
    del dataset
    gc.collect()
    pa.default_memory_pool().release_unused()

    from tools.training.common.dataset import ProjectedMetadata
    from lerobot.datasets.dataset_reader import DatasetReader
    from lerobot.datasets.feature_utils import get_hf_features_from_features
    from lerobot.datasets.io_utils import hf_transform_to_torch
    import pyarrow.dataset as arrow_dataset

    meta = ProjectedMetadata(repo_id, root=output)
    if meta.total_frames != total_frames or meta.total_episodes != len(records):
        raise AssertionError("Official reader totals mismatch")
    if lite:
        validate_shards(meta, records, gray_keys)
    for record in records:
        # Keep only this episode in RAM, without expanding all tactile rows into
        # an on-disk HF cache. Official reader still checks images and padding.
        episode_index = record["episode_index"]
        table = arrow_dataset.dataset(output / meta.get_data_file_path(episode_index), format="parquet").to_table(
            filter=arrow_dataset.field("episode_index") == episode_index,
            use_threads=False,
        )
        reader = DatasetReader(
            meta=meta, root=output, episodes=[episode_index], tolerance_s=1e-4,
            video_backend="pyav", delta_timestamps={"action": [i / fps for i in range(8)]},
            image_transforms=None,
        )
        reader.hf_dataset = datasets.Dataset(table, info=datasets.DatasetInfo(
            features=get_hf_features_from_features(meta.features)))
        reader.hf_dataset.set_transform(hf_transform_to_torch)
        reader._build_index_mapping()
        if not reader._check_cached_episodes_sufficient() or len(reader) != record["frames"]:
            raise AssertionError("Official reader episode rows or video files mismatch")
        block = reader.hf_dataset.with_format("numpy")
        source_path = Path(record["source"])
        _, expected_arrays, expected_action, expected_state, *_ = load_episode(source_path, args.task, packages, lite=lite)
        end = record["frames"]
        np.testing.assert_array_equal(np.asarray(block["action"]), expected_action)
        np.testing.assert_array_equal(np.asarray(block["observation.state"]), expected_state[record["source_start_frame"]:])
        if lite:
            for key, node in expected_arrays.items():
                if node.path in (*SENSOR_CLOCKS, "contact_report_fresh"):
                    stored_values = np.asarray(table[key].to_pylist()).reshape(end, -1)
                    np.testing.assert_array_equal(stored_values, node.node)
                elif node.path == "finger_wrench":
                    np.testing.assert_array_equal(block[key], node.node[:, node.selection[0]])
        for index in sorted({0, (end - 1) // 2, end - 1}):
            item = reader.get_item(index)
            stored = block[index]
            sensor_cache = {}
            for key, node in expected_arrays.items():
                expected = raw_frame(node, index, sensor_cache)
                if lite and node.path == "tactile":
                    decoded = item[tactile_video_key(key)].numpy()
                    gray = tacmap_image(expected)
                    np.testing.assert_array_equal(np.rint(decoded * 255), np.broadcast_to(gray, (3, *gray.shape)))
                    continue
                if lite and node.path in (*SENSOR_CLOCKS, "contact_report_fresh"):
                    continue
                if key.startswith(TELEOP):
                    # Check the stored float64 values before the reader converts them to tensors.
                    np.testing.assert_array_equal(np.asarray(table[key][index].as_py()), expected)
                    np.testing.assert_array_equal(item[key].numpy(), expected.astype(item[key].numpy().dtype))
                    continue
                np.testing.assert_array_equal(np.asarray(stored[key]), expected)
                np.testing.assert_array_equal(item[key].numpy(), expected)
            for camera in first_videos:
                image = item[f"observation.images.{camera}"]
                if tuple(image.shape) != features[f"observation.images.{camera}"]["shape"]:
                    raise AssertionError(f"Official reader image shape mismatch: {camera}")
                if camera in masked and image.any():
                    raise AssertionError(f"Restricted camera contains non-black pixels: {camera}")
        if reader.get_item(end - 1)["action_is_pad"].tolist() != [False] + [True] * 7:
            raise AssertionError("Incorrect action padding at episode boundary")
        del expected_arrays, table, block, reader, item, stored, sensor_cache
        gc.collect()
        pa.default_memory_pool().release_unused()
        print(json.dumps({"validated_episode": episode_index, "frames": end}), flush=True)

    sensor = m0.get("tactile") or m0["contacts"]["conventions"]
    report = {
        "passed": True, "lerobot_package": importlib.metadata.version("lerobot"),
        "format": "LeRobot v3", "repo_id": repo_id, "task_name": args.task,
        "parquet_compression": args.parquet_compression,
        "parquet_compression_level": 3 if args.parquet_compression == "zstd" else None,
        "task_text": task_text, "source_action_pose_frame": action_pose_frame,
        "action_pose_frame": MIDPOINT_FRAME, "state_pose_frame": MIDPOINT_FRAME, "state_layout": HAND_FIRST,
        "frame_definition": "Midpoint of bilateral panda_link0 origins; +Y horizontal right-to-left, +Z world up, +X = Y cross Z",
        "source_root": str(source), "output": str(args.output.absolute()),
        "episodes": len(records), "frames": total_frames, "fps": fps,
        "converted": records, "skipped": skipped, "source_packages": packages,
        "operation_mode": m0["operation_mode"], "selected_sides": list(SIDES),
        "camera_map": {name: video.stem for name, video in first_videos.items()}, "skip_static_frames": False,
        "state_representation": "right hand joints, right midpoint wrist xyz+rot6d, left hand joints, left midpoint wrist xyz+rot6d",
        "action_representation": "right hand targets, right absolute midpoint wrist xyz+rot6d, left hand targets, left absolute midpoint wrist xyz+rot6d",
        "rotation_6d_convention": "first two columns of the rotation matrix concatenated: [R00,R10,R20,R01,R11,R21]",
        "array_storage": ("tactile per side/finger (240,240); " if m0.get("tactile") else "")
                         + "finger_wrench per side (5,6); numeric Array2D",
        "model_input_selection": "required in model adapter; stored observation features are not an automatic model input contract",
        "state_dim": features["observation.state"]["shape"][0],
        "action_dim": features["action"]["shape"][0],
        "stored_features": list(features),
        "tactile_units": "mm" if m0.get("tactile") else None,
        "finger_order": sensor["fingers"],
        "finger_wrench": {key: sensor[key] for key in
                          ("wrench_components", "wrench_units", "wrench_frame", "wrench_origin")},
        "tactile_statistics": None,
        "numeric_storage": "action and state float32; tactile and wrench preserve source dtype",
        "excluded": ["arm joint angles", "velocities", "object truth", "task internal state",
                     "depth", "contact flags and clocks",
                     "initialization", "diagnostics", "final_observation", "preview videos"],
        "validation": "All converted action/state rows compared; sampled tactile/wrench values and shapes, official reader totals, images and action padding checked",
        "validation_loading": "One episode at a time in Arrow RAM; official DatasetReader; no full tactile HF data cache",
    }
    if lite:
        if masked:
            report["black_cameras"] = masked
        report.update(dataset_variant="lite-v1", tactile_units="gray_level", tactile_encoding=TACMAP_ENCODING,
                      array_storage="TacMap Y plane in H.264 per finger; float32 wrench per side",
                      numeric_storage="float32 state, action and wrench; float64 sensor clocks; boolean freshness",
                      validation="All tactile Y bytes, offsets, PTS, action, state, wrench, clock and freshness rows. Sampled RGB and padding.")
        report["excluded"].remove("contact flags and clocks")
        if packages:
            # One portable Core fixture per task is sufficient for task-default resets.
            fixture = Path("reset") / candidates[0].name
            shutil.copytree(candidates[0] / "episode.zarr", output / fixture / "episode.zarr")
            shutil.copyfile(candidates[0] / "metadata.json", output / fixture / "metadata.json")
            report.update(reset_episode=str(fixture), source_root="core", output=args.task)
            for record in records:
                record["source"] = f"core/{args.task}/{record['episode_id']}"
    if packages and "teleop" in packages:
        report["teleop"] = "Raw glove poses, validity and Vive poses in observation.teleop.*; missing poses are NaN, no normalization stats"
    else:
        report["excluded"].append("teleop")
    (provenance / "conversion_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    if lite:
        from tools.data.download_lite import write_manifest
        write_manifest(output)
    return total_frames


if __name__ == "__main__":
    main()
