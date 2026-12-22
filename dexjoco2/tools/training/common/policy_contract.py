"""One explicit data/control contract shared by training and simulation workers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from dexjoco2_common.tacmap_image import TACMAP_ENCODING

from .transforms import action_from_rotation6d, pose_to_rotation6d, transform_wrist6d

MODES = {
    "single_right": ("right",),
    "bimanual": ("right", "left"),
}
RGB_SOURCES = ("standard", "randomized", "both", "full")
# The cabinet object must be identified by touch, even when both wrists were recorded.
TASK_CAMERA_EXCLUSIONS = {"cabinet_retrieval": ("wrist_right", "wrist_left")}
ROTATION = "first two columns of the rotation matrix concatenated: [R00,R10,R20,R01,R11,R21]"


MIDPOINT_FRAME = "dual_base_midpoint_flu"
HAND_FIRST = "per_side_hand_then_wrist"


FINGERS = ("thumb", "index", "middle", "ring", "pinky")
TACTILE_SHAPE = (240, 240)


def tactile_keys(sides):
    return [f"observation.tactile.{side}.{finger}" for side in sides for finger in FINGERS]


def tactile_video_key(sensor_key):
    _, _, side, finger = sensor_key.split(".")
    return f"observation.images.tactile_{side}_deform_{finger}"


def validate_gray_features(features, keys, fps):
    for key in keys:
        video = tactile_video_key(key)
        feature = features.get(video, {})
        info = feature.get("info", {})
        if (feature.get("dtype") != "video" or tuple(feature.get("shape", ())) != (3, *TACTILE_SHAPE)
                or info.get("video.codec") != "h264" or info.get("video.color_range") != "pc"
                or info.get("video.pix_fmt") != "yuv420p" or info.get("video.fps") != fps
                or (info.get("video.extra_options") or {}).get("qp") != "0"):
            raise ValueError(f"Missing or invalid lossless TacMap video {video}")


WRENCH_SHAPE = (len(FINGERS), 6)
TACTILE_MODALITIES = ("deform_map", "finger_wrench")
TACTILE_PREFIXES = ("observation.tactile.", "observation.finger_wrench.")
WRENCH_CONVENTION = {
    "wrench_components": ["Fx", "Fy", "Fz", "Tx", "Ty", "Tz"],
    "wrench_units": ["N", "N", "N", "N*m", "N*m", "N*m"],
    "wrench_frame": "elastomer rigid-link local axes",
    "wrench_origin": "elastomer rigid-link origin",
}


def tactile_features(sides, modalities):
    if set(modalities).difference(TACTILE_MODALITIES) or len(modalities) != len(set(modalities)):
        raise ValueError(f"Expected unique tactile modalities from {TACTILE_MODALITIES}, got {modalities}")
    features = {}
    if "deform_map" in modalities:
        features.update(dict.fromkeys(tactile_keys(sides), TACTILE_SHAPE))
    if "finger_wrench" in modalities:
        features.update({f"observation.finger_wrench.{side}": WRENCH_SHAPE for side in sides})
    return features


def tactile_metadata(sensor):
    return {
        "fingers": list(sensor.get("fingers", ())),
        "depth_unit": sensor.get("tactile_unit"),
        "finger_wrench": {
            key: list(sensor.get(key, ())) if isinstance(value, list) else sensor.get(key)
            for key, value in WRENCH_CONVENTION.items()
        },
    }


def validate_tactile_metadata(metadata, modalities):
    if modalities and metadata.get("fingers") != list(FINGERS):
        raise ValueError("Tactile metadata must specify the canonical finger order")
    if "deform_map" in modalities:
        if (metadata.get("encoding"), metadata.get("depth_unit")) not in (
            (None, "mm"), (TACMAP_ENCODING, "gray_level")
        ):
            raise ValueError("Expected millimetres or versioned TacMap gray levels")
    if "finger_wrench" in modalities and metadata.get("finger_wrench") != WRENCH_CONVENTION:
        raise ValueError("Finger wrench must use the elastomer axes/origin, N and N*m, and Fx/Fy/Fz/Tx/Ty/Tz")


def validate_tactile_features(features, expected):
    for key, shape in expected.items():
        feature = features.get(key, {})
        if feature.get("dtype") != "float32" or tuple(feature.get("shape", ())) != shape:
            raise ValueError(f"Missing or invalid {key}: expected float32 {shape}")


def policy_tactile(policy, contract, *, fresh=False):
    if policy.type == "pi05":
        raise ValueError("Select pi05_dex, pi05_deform or pi05_wrench. Stock PI05 checkpoints are unsupported.")
    if policy.type == "pi05_wrench":
        from tools.training.policies.pi05_wrench import bind_tactile

        return bind_tactile(policy, contract["sides"], fresh=fresh)
    if policy.type in ("act_deform", "diffusion_deform", "pi05_deform"):
        if policy.type == "act_deform":
            from tools.training.policies.act_deform import bind_tactile
        elif policy.type == "diffusion_deform":
            from tools.training.policies.diffusion_deform import bind_tactile
        else:
            from tools.training.policies.pi05_deform import bind_tactile

        modalities = bind_tactile(policy, contract["sides"], fresh=fresh)
        if modalities:
            encoding = contract.get("tactile", {}).get("encoding", "mm")
            if "tactile" in contract:
                validate_tactile_metadata(contract["tactile"], modalities)
            if fresh:
                policy.tactile_encoding = encoding
            elif policy.tactile_encoding != encoding:
                raise ValueError("Checkpoint tactile encoding differs from the dataset")
        return modalities
    modalities = tuple(getattr(policy, "tactile_modalities", ()))
    tactile_features(contract["sides"], modalities)
    return modalities


def control_sides(mode):
    if mode not in MODES:
        raise ValueError(f"Unsupported control mode {mode!r}. Choose from {', '.join(MODES)}")
    return MODES[mode]


def black_cameras(task, operation_mode, cameras):
    """Keep RGB slots aligned across tasks, including randomized replay views."""
    active = control_sides(operation_mode)
    excluded = set(TASK_CAMERA_EXCLUSIONS.get(task, ()))
    excluded.update(f"wrist_{side}" for side in MODES["bimanual"] if side not in active)
    return [name for name in cameras if name.removeprefix("randomized_") in excluded]


def _verify_contract(contract):
    if tuple(contract["sides"]) != control_sides(contract["control_mode"]):
        raise ValueError("Control sides do not match the control mode")
    if contract["signature"] != signature(contract):
        raise ValueError("Corrupt control contract")


def validate_contract(contract):
    """Reject stale simulator configurations that would expose restricted pixels."""
    _verify_contract(contract)
    mode = "single_right" if contract.get("inactive_left") else contract["control_mode"]
    required = black_cameras(contract["task"], mode, contract["cameras"])
    if contract.get("masked_cameras", []) != required:
        raise ValueError("Camera restrictions have changed. Regenerate the evaluation configuration.")


def rgb_streams_for(source):
    return ("standard", "randomized") if source in ("both", "full") else (source,)


def select_rgb(streams, requested=None):
    """Resolve an offline source independently of the simulator camera names."""
    source = requested or ("standard" if "standard" in streams else "randomized")
    if not all(name in streams for name in rgb_streams_for(source)):
        raise ValueError(f"RGB source {source!r} unavailable. Installed sources: {', '.join(streams) or 'none'}")
    return source


def camera_view(features, sides, task, *, merged=False, packages=None):
    """Omit restricted cameras for one policy or keep black slots in a shared layout."""
    excluded = TASK_CAMERA_EXCLUSIONS.get(task, ())
    cameras = ["ego", *(f"wrist_{s}" for s in sides)]
    cameras = [c for c in cameras if merged or c not in excluded]
    # Older single-package randomized exports used the same keys as standard RGB.
    packages = packages or ()
    primary = "randomized" if "rgb_randomized" in packages and "rgb_standard" not in packages else "standard"
    streams, shapes = {}, {}
    for source, prefix in ((primary, ""), ("randomized", "randomized_")):
        keys = [f"observation.images.{prefix}{c}" for c in cameras]
        if not any(key in features for key in keys):
            continue
        for camera, key in zip(cameras, keys, strict=True):
            f = features.get(key, {})
            if f.get("dtype") != "video" or len(f["shape"]) != 3 or f["shape"][0] != 3:
                raise ValueError(f"Missing or invalid CHW RGB video: {key}")
            if shapes.setdefault(camera, f["shape"]) != f["shape"]:
                raise ValueError(f"Standard and randomized resolutions differ for {camera}")
        streams[source] = prefix
    if not streams:
        raise ValueError("Training requires RGB videos. Install --modalities rgb or --modalities randomized.")
    view = {"cameras": cameras, "image_shapes": shapes, "rgb_streams": streams}
    if merged and excluded:
        view["masked_cameras"] = [camera for camera in cameras if camera in excluded]
    return view


def _legacy_right_only(contract):
    """Recover missing arm metadata from a matching legacy single-task export."""
    if "rgb_streams" in contract or not contract.get("root"):
        return False
    path = Path(contract["root"]) / "provenance/conversion_report.json"
    if not path.is_file():
        return False
    report = json.loads(path.read_text())
    episodes = sorted(report["converted"], key=lambda row: row["episode_index"])
    if (not report.get("passed") or report["task_name"] != contract["task"]
            or [row["source"] for row in episodes] != contract["source_episodes"]):
        raise ValueError(f"Legacy source report does not match merged episodes: {path}")
    return report.get("operation_mode") == "single_right"


def source_metadata_digest(root):
    """Detect replaced tasks before applying saved offsets, masks and training statistics."""
    digest = hashlib.sha256()
    report = root / "provenance/conversion_report.json"
    for path in (root / "meta/info.json", root / "meta/tasks.parquet", root / "meta/stats.json",
                 report if report.is_file() else root / "provenance.json"):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def merged_sources(root):
    path = Path(root) / "sources.json"
    sources = json.loads(path.read_text())
    if not sources or any(not isinstance(value, dict) for value in sources.values()):
        raise ValueError(f"{path}: run multi_task.merge_dataset to create a merged dataset with tactile columns")
    for name, contract in sources.items():
        if contract["task"] != name:
            raise ValueError(f"{path}: invalid control contract for {name}")
        # Verify the original manifest before deriving the multi-task policy view.
        # Older datasets contain real wrist streams without any masking declaration.
        _verify_contract(contract)
        if "virtual" in contract:
            source = (path.parent / contract["root"]).resolve()
            if not (source / "meta/info.json").is_file():
                raise FileNotFoundError(f"Missing source dataset {source}. Restore it or rerun dexjoco2-merge.")
            if source_metadata_digest(source) != contract["virtual"]["metadata_sha256"]:
                raise ValueError(f"Source metadata changed at {source}. Rerun dexjoco2-merge.")
            contract["root"] = str(source)
            fixture = Path(contract["source_episodes"][0])
            if fixture.parent == Path("reset"):
                contract["source_episodes"][0] = str(source / fixture)
        elif contract.get("root") == ".":
            contract["root"] = str(Path(root).resolve())
            contract["source_episodes"][0] = str(Path(contract["root"]) / contract["source_episodes"][0])
        # Portable Lite merges made before inactive_left was recorded still have a reset fixture.
        if "inactive_left" not in contract and contract.get("source_episodes"):
            fixture = Path(contract["source_episodes"][0])
            if fixture.is_relative_to(Path(root).resolve() / "reset") and (fixture / "metadata.json").is_file():
                right_only = json.loads((fixture / "metadata.json").read_text())["operation_mode"] == "single_right"
            else:
                right_only = _legacy_right_only(contract)
            if right_only:
                contract["inactive_left"] = True
                contract["masked_cameras"] = black_cameras(name, "single_right", contract["cameras"])
                contract["signature"] = signature(contract)
        if name in TASK_CAMERA_EXCLUSIONS or "rgb_streams" not in contract:
            features = json.loads((Path(root) / "meta/info.json").read_text())["features"]
            view = camera_view(features, contract["sides"], name, merged=True)
            if "rgb_streams" in contract:
                del view["rgb_streams"]
            contract.update(view)
            contract["signature"] = signature(contract)
    return sources


def read_contract(root, mode, task=None):
    """Read and validate the dataset representation and selected policy view."""
    root = Path(root).expanduser().resolve()
    sides = control_sides(mode)
    info = json.loads((root / "meta/info.json").read_text())
    if (root / "sources.json").is_file():
        if mode != "bimanual" or task is not None:
            raise ValueError("Use the multi_task entry point and bilateral control for merged datasets")
        sources = merged_sources(root)
        result = dict(next(iter(sources.values())), task=None, root=str(root), source_episodes=[],
                      task_signatures={name: contract["signature"] for name, contract in sources.items()})
        result.pop("masked_cameras", None)
        result.pop("inactive_left", None)
        result.pop("virtual", None)
        # The index lists whole sources in manifest order. Episode indices
        # remain absolute in subsets, even when tasks share a language instruction.
        offset = 0
        for source in sources.values():
            end = offset + len(source["source_episodes"])
            if source.get("inactive_left"):
                result.setdefault("inactive_left_ranges", []).append([offset, end, source["task"]])
            if source.get("masked_cameras"):
                if end == offset:
                    raise ValueError("Missing episode provenance for camera masking")
                result.setdefault("camera_mask_ranges", []).append(
                    [offset, end, source["instruction"], source["masked_cameras"]]
                )
            offset = end
        if "camera_mask_ranges" in result and offset != info["total_episodes"]:
            raise ValueError("Merged episode count differs from camera mask provenance")
        if any(tuple(info["features"][key]["shape"]) != (62,) for key in result["indices"]):
            raise ValueError("Merged state and action must be 62D")
        result["signature"] = signature(result)
        return result
    old = root / "provenance/conversion_report.json"
    if old.is_file():
        p = json.loads(old.read_text())
        if p.get("passed") is not True or p.get("rotation_6d_convention") != ROTATION:
            raise ValueError("Conversion must pass and declare the matrix-column rotation6d convention")
        if p.get("selected_sides") != ["right", "left"]:
            raise ValueError("Expected a complete bilateral source")
        layout = p.get("state_layout", "wrists_then_hands")
        source_sides = ("right", "left")
        task_name, text = p["task_name"], p.get("task_text", p["task_name"])
        if layout == HAND_FIRST:
            if p.get("action_pose_frame") != MIDPOINT_FRAME or p.get("state_pose_frame") != MIDPOINT_FRAME:
                raise ValueError("Hand-first data must declare midpoint wrists for state and action")
        elif layout != "wrists_then_hands" or "world" not in p.get("action_pose_frame", ""):
            raise ValueError("Unsupported wrist frame or feature layout")
        episodes = p["converted"]
        if any(e.get("source_start_frame", 0) != 0 for e in episodes):
            raise ValueError("Trimmed source episodes require an explicit initialization implementation")
    else:
        p = json.loads((root / "provenance.json").read_text())
        source_sides = tuple(p["active_sides"])
        if source_sides not in MODES.values():
            raise ValueError("Unrecognized source side ordering")
        if "rotation6d (matrix columns)" not in p.get("action", ""):
            raise ValueError("Unrecognized action rotation convention; reconvert explicitly")
        layout = "per_side"
        task_name, text, episodes = p["task"], p["instruction"], p["episodes"]
    if task is not None and task != task_name:
        raise ValueError(f"--task={task} differs from dataset task={task_name}")
    if not set(sides).issubset(source_sides):
        raise ValueError(f"Dataset has {source_sides}; cannot select {sides}")
    features = info["features"]
    source_dim = 31 * len(source_sides)
    indices = {}
    for key in ("observation.state", "action"):
        if list(features[key]["shape"]) != [source_dim]:
            raise ValueError(f"Unexpected {key} shape; expected {source_dim}D")
        if layout == "wrists_then_hands" and key == "observation.state":
            idx = [*range(9), *range(18, 40)] if sides == ("right",) else list(range(62))
        else:
            idx = [
                i for s in sides for i in range(31 * source_sides.index(s), 31 * (source_sides.index(s) + 1))
            ]
        indices[key] = idx
        names = features[key].get("names")
        if layout == "wrists_then_hands":
            expected = (
                ["right"] * 9 + ["left"] * 9 + ["right"] * 22 + ["left"] * 22
                if key == "observation.state"
                else ["right"] * 31 + ["left"] * 31
            )
            if (
                not names
                or len(names) != 62
                or any(not n.startswith(s + ".") for n, s in zip(names, expected, strict=True))
            ):
                raise ValueError(f"Unexpected legacy {key} component names/order")
    if layout == "wrists_then_hands":
        state_names = features["observation.state"]["names"]
        action_names = features["action"]["names"]
        if [state_names[i] for i in [*range(9), *range(18, 40)]] != action_names[:31] or [
            state_names[i] for i in [*range(9, 18), *range(40, 62)]
        ] != action_names[31:]:
            raise ValueError("State/action hand joint ordering differs")
    if layout == HAND_FIRST:
        names = features["action"].get("names")
        if not names or len(names) != 62 or names != features["observation.state"].get("names"):
            raise ValueError("Expected identical bilateral hand-first feature names")
        for i, side in enumerate(source_sides):
            hand = names[i * 31:i * 31 + 22]
            wrist = names[i * 31 + 22:(i + 1) * 31]
            if (len(set(hand)) != 22 or not all(n.startswith(side + ".") for n in hand)
                    or wrist != wrist_names(side)):
                raise ValueError(f"Invalid hand/wrist feature order for {side}")
    result = {
        "task": task_name,
        "instruction": text,
        "control_mode": mode,
        "sides": list(sides),
        "state_layout": layout,
        "indices": indices,
        "dim": 31 * len(sides),
        "fps": info["fps"],
        **camera_view(features, sides, task_name, packages=p.get("source_packages")),
        "rotation": ROTATION,
        "action_frame": MIDPOINT_FRAME if layout == HAND_FIRST else "absolute_world",
        "root": str(root),
        "feature_names": {key: features[key].get("names") for key in indices},
        "tactile": {"depth_unit": p.get("tactile_units"), "fingers": p.get("finger_order"),
                    "finger_wrench": p.get("finger_wrench")},
        "source_episodes": [e["source"] for e in sorted(episodes, key=lambda e: e["episode_index"])],
    }
    if mode == "bimanual" and p.get("operation_mode") == "single_right":
        result["inactive_left"] = True
        result["masked_cameras"] = black_cameras(task_name, p["operation_mode"], result["cameras"])
    if p.get("tactile_encoding"):
        result["tactile"]["encoding"] = p["tactile_encoding"]
    if p.get("reset_episode"):
        fixture = Path(p["reset_episode"])
        if fixture.parent != Path("reset") or fixture.name == "..":
            raise ValueError("Invalid reset episode path")
        result["source_episodes"][0] = str(root / fixture)
    result["signature"] = signature(result)
    return result


def signature(contract):
    """Hash the task and physical control semantics independently of filesystem location."""
    keys = (
        "task",
        "control_mode",
        "sides",
        "state_layout",
        "indices",
        "dim",
        "fps",
        "cameras",
        "image_shapes",
        "masked_cameras",
        "camera_mask_ranges",
        "inactive_left",
        "inactive_left_ranges",
        "rotation",
        "action_frame",
        "feature_names",
        "tactile",
        "task_signatures",
    )
    return hashlib.sha256(json.dumps({k: contract[k] for k in keys if k in contract}, sort_keys=True).encode()).hexdigest()


def wrist_names(side):
    return [f"{side}.wrist_{axis}" for axis in "xyz"] + [f"{side}.wrist_rot6d_{j}" for j in range(6)]


def encode_state(wrist_pose, joint_positions, contract, world_from_center=None):
    """Encode measured wrists and hands in the same order as the projected training state."""
    idx = [("right", "left").index(s) for s in contract["sides"]]
    pose = pose_to_rotation6d(np.asarray(wrist_pose)[idx])
    hand = np.asarray(joint_positions)[idx, 7:]
    if hand.shape != (len(idx), 22):
        raise ValueError("Expected 7 arm + 22 hand joints per side")
    if contract["state_layout"] == HAND_FIRST:
        pose = transform_wrist6d(pose, world_from_center)
        values = np.concatenate((hand, pose), axis=-1).reshape(-1)
    elif contract["state_layout"] == "wrists_then_hands":
        values = np.r_[pose.reshape(-1), hand.reshape(-1)]
    else:
        values = np.concatenate((pose, hand), axis=-1).reshape(-1)
    if values.shape != (contract["dim"],) or not np.isfinite(values).all():
        raise ValueError("Invalid measured state")
    return values.astype(np.float32)


def decode_policy_action(values, contract, world_from_center=None):
    """Convert physical policy targets to the simulator's world xyz+wxyz+hand order."""
    blocks = np.asarray(values, dtype=np.float64).reshape(len(contract["sides"]), 31)
    if contract["state_layout"] == HAND_FIRST:
        world_pose = transform_wrist6d(blocks[:, 22:], world_from_center, to_world=True)
        blocks = np.concatenate((world_pose, blocks[:, :22]), axis=-1)
    return action_from_rotation6d(blocks)
