"""Per-rollout evidence. The offline reader needs only the Python standard library."""

from base64 import b64decode, b64encode
import hashlib
import math
import struct
import zlib

from .bundle import CONTROL_HZ, HZ, RULES, canonical, digest, is_digest
from .protocol import ASYNC, integer

TICKS = HZ // CONTROL_HZ
STATE_HZ = 2
INTERVAL = HZ // STATE_HZ
MAX_BLOCK = 2 << 20

# Object order follows the task's native object_pose. Discrete changes trigger an
# extra snapshot between regular samples. Only these task fields can leave the run.
# task: (object count, event signals, measurements at every snapshot)
TASKS = {
    "assembly": (2, "bottom_contact", "contact_duration insertion_depth bottom_error lateral_error angle_error_degrees"),
    "cabinet_retrieval": (3, "corn_in_region apple_in_region failed", "region_duration cabinet_joint_position"),
    "card_swiping": (2, "swipe_completed swipe_in_slot swipe_attempt failure_code", "detector_contact_times"),
    "childproof_bottle": (2, "clutch_engaged unlocked cap_held failure_code", "press_force_n accumulated_angle_rad lift_m open_duration"),
    "click_mouse": (4, "mouse_on_pad pad_contact left_contact left_pressed click_count screen_on", "mouse_joint_position"),
    "fold_glasses": (5, "temples_folded glasses_inside case_closed", "temple_angles_degrees lid_angle_degrees glasses_com_in_case"),
    "hammer_nail": (2, "face_contact hammer_contact_count failure_code", "peak_force insertion_depth hammer_impulse"),
    "hanoi": (4, "blocks_threaded stack_ordered stack_supported stack_stable illegal_stack", "stack_duration"),
    "insert_usb": (2, "bottom_contact", "contact_duration insertion_guide_state"),
    "microwave_cook": (8, "bun_grasped bun_picked_up bun_on_target_plate placement_ready door_closed button_pressed button_press_count failure_code",
                       "microwave_joint_position tongs_joint_position placement_hold"),
    "photograph": (2, "subject_framed axis_aligned shutter_pressed shutter_press_count screen_flash", "shutter_travel axis_angle_degrees"),
    "pick_bucket": (3, "handle_grasped soda_com_inside", "basket_corner_lift success_hold"),
    "pipette_transfer": (3, "liquid_task_flags failed failure_code", "button_joint_state liquid_volumes_ul reaction_state"),
    "power_screwdriving": (5, "picked_up trigger_pressed bit_contact valid_operation socket_engaged", "trigger_travel_m insertion_m spindle_speed_rad_s"),
    "safe_unlocking": (14, "keypad_pressed keypad_event_count unlocked door_unlocked failure_code", "angle_degrees door_angle_degrees"),
    "unlock_phone": (2, "screen_on key_contacts code_length unlocked desktop_visible failed", "unlock_elapsed"),
    "water_plant": (3, "spray_active spray_count plant_hit", "trigger_angle"),
    "weigh_boxes": (3, "box_in_bin box_settled box_hand_contact wrong_box_discarded", "disposal_duration"),
}


def _encode(rows, fmt):
    """XOR each row with its predecessor, then group corresponding bytes for DEFLATE."""
    layout = struct.Struct("<" + str(len(rows[0])) + fmt)
    previous = 0
    raw = bytearray()
    for row in rows:
        packed = layout.pack(*row)
        if fmt == "f" and layout.unpack(packed) != tuple(row):
            raise ArithmeticError("Conversion to float32 would lose precision")
        value = int.from_bytes(packed, "little")
        raw.extend((value ^ previous).to_bytes(layout.size, "little"))
        previous = value
    return b"".join(raw[i::layout.size] for i in range(layout.size))


def _decode(data, count, dim, fmt):
    layout = struct.Struct("<" + str(dim) + fmt)
    raw = bytearray(len(data))
    for i in range(layout.size):
        raw[i::layout.size] = data[i*count:(i+1)*count]
    previous = 0
    for pos in range(0, len(raw), layout.size):
        previous ^= int.from_bytes(raw[pos:pos + layout.size], "little")
        row = layout.unpack(previous.to_bytes(layout.size, "little"))
        if not all(map(math.isfinite, row)):
            raise ValueError("Non-finite trajectory")
        yield row


def pack(actions, robot, objects, frames, held, initial_target, reset, record, paths):
    """Create one self-contained attempt journal, so resume and extension never need worker logs."""
    try:
        block = _encode(actions, "f")
        dtype = "float32"
    except ArithmeticError:
        block = _encode(actions, "d")
        dtype = "float64"
    block += _encode(robot, "f") + _encode(objects, "f")
    ack = record["reset"]
    meta = dict(recipe=reset["recipe"], recipe_sha256=ack["recipe_sha256"], judgement_sha256=ack["judgement_sha256"],
                world_from_midpoint=reset["world_from_midpoint"], action_dtype=dtype, held_mask=hex(held),
                initial_world_target=initial_target, object_pose_paths=paths, frames=frames,
                length=len(block), sha256=hashlib.sha256(block).hexdigest())
    return dict(replay=meta, trajectory=b64encode(zlib.compress(block, 1)).decode("ascii"),
                replay_sha256=_binding(record["result"], meta))


def _binding(row, meta):
    # Extending a run changes only the result's run fingerprint.
    return digest([dict(row, run_sha256=None), meta])


def local_block(record):
    """Bound decompression even when a local attempt file has been edited."""
    if ("replay" not in record or "trajectory" not in record
            or record.get("replay_sha256") != _binding(record["result"], record["replay"])):
        raise ValueError("Missing replay or mismatched attempt")
    decoder = zlib.decompressobj()
    try:
        block = decoder.decompress(b64decode(record["trajectory"], validate=True), MAX_BLOCK + 1)
    except zlib.error as exc:
        raise ValueError("Invalid local trajectory") from exc
    if (len(block) > MAX_BLOCK or not decoder.eof or decoder.unused_data
            or hashlib.sha256(block).hexdigest() != record["replay"]["sha256"]):
        raise ValueError("Damaged local trajectory")
    return block


def identity(case, row, offset):
    return dict(episode_id=case["episode_id"], pair_id=case["pair_id"], attempt=row["attempt"],
                case_sha256=row["case_sha256"], result_sha256=digest(row), fixture_sha256=case["fixture_sha256"],
                physics_seed=case["physics_seed"], visual_seed=case["visual_seed"], policy_seed=case["policy_seed"],
                language_seed=case["language_seed"], instruction_id=case["instruction_id"],
                elapsed_ticks=row["elapsed_ticks"], termination_reason=row["termination_reason"],
                action_frame=RULES["pose_frame"], physics_hz=HZ, control_hz=CONTROL_HZ, state_hz=STATE_HZ,
                encoding="little_endian_xor_byte_shuffle", offset=offset)


def _numeric(value, depth=0):
    if isinstance(value, list):
        return depth < 2 and 0 < len(value) <= 32 and all(_numeric(x, depth + 1) for x in value)
    return type(value) in (bool, int, float) and math.isfinite(value)


def _dimensions(case, meta):
    controls = (meta["elapsed_ticks"] + TICKS - 1) // TICKS
    samples = len(meta["frames"])
    dim = 31 if case["operation_mode"] == "single_right" else 62
    objects = 7 * TASKS[case["task"]][0]
    return controls, samples, dim, objects


def block_size(case, meta):
    controls, samples, dim, objects = _dimensions(case, meta)
    return controls * dim * {"float32": 4, "float64": 8}[meta["action_dtype"]] + samples * (dim + objects) * 4


def check_metadata(meta, case, row, offset, pairs):
    fixed = identity(case, row, offset)
    extra = {"recipe_sha256", "judgement_sha256", "world_from_midpoint", "action_dtype",
             "held_mask", "initial_world_target", "object_pose_paths", "frames", "length", "sha256"}
    if case["condition"] == "standard":
        extra.add("recipe")
    if (not isinstance(meta, dict) or meta.keys() != fixed.keys() | extra
            or canonical({k: meta[k] for k in fixed}) != canonical(fixed)
            or not all(is_digest(meta[k]) for k in ("sha256", "recipe_sha256", "judgement_sha256"))):
        raise ValueError("Invalid replay identity or fingerprints")
    objects, signals, measurements = TASKS[case["task"]]
    paths = meta["object_pose_paths"]
    if (not isinstance(paths, list) or len(paths) != objects
            or not all(isinstance(p, str) and p.startswith("/World/") for p in paths) or len(set(paths)) != objects):
        raise ValueError("Invalid object pose order")
    pair = meta["recipe_sha256"], meta["judgement_sha256"], paths
    if pairs.setdefault(case["pair_id"], pair) != pair:
        raise ValueError("Different replay settings in paired episodes")
    if "recipe" in meta:
        recipe = meta["recipe"]
        if (not isinstance(recipe, dict) or recipe.get("type") != "scene_layout"
                or not isinstance(recipe.get("layout"), dict) or recipe["layout"].get("task") != case["task"]
                or recipe["layout"].get("seed") != case["physics_seed"] or digest(recipe) != pair[0]):
            raise ValueError("Invalid reset recipe")
    transform = meta["world_from_midpoint"]
    if (not isinstance(transform, list) or len(transform) != 4
            or any(not isinstance(r, list) or len(r) != 4 for r in transform)
            or not all(type(x) in (int, float) and math.isfinite(x) for r in transform for x in r)
            or transform[3] != [0, 0, 0, 1] or transform[2][:3] != [0, 0, 1]
            or transform[0][2] != 0 or transform[1][2] != 0
            or abs(math.hypot(*transform[0][:2]) - 1) > 1e-6
            or transform[1][:2] != [-transform[0][1], transform[0][0]]):
        raise ValueError("Invalid replay coordinate transform")

    keys = (signals + " " + measurements).split()
    frames = meta["frames"]
    last = row["elapsed_ticks"]
    if not isinstance(frames, list) or not 2 <= len(frames) <= (last + TICKS - 1) // TICKS + 1:
        raise ValueError("Invalid snapshot count")
    ticks = set()
    previous = -1
    for frame in frames:
        if not isinstance(frame, dict) or frame.keys() != {"tick", *keys} or not all(_numeric(frame[k]) for k in keys):
            raise ValueError("Unexpected task state")
        tick = frame["tick"]
        if not integer(tick) or not previous < tick <= last or (tick != last and tick % TICKS):
            raise ValueError("Invalid state tick")
        ticks.add(tick)
        previous = tick
    if last not in ticks or not ticks.issuperset(range(0, last, INTERVAL)):
        raise ValueError("Missing initial, periodic or final state")
    steps, _, _, _ = _dimensions(case, meta)
    mask = meta["held_mask"]
    if not isinstance(mask, str) or len(mask) > 2 + (steps + 3) // 4:
        raise ValueError("Invalid action hold mask")
    held = int(mask, 16)
    async_mode = case["mode"] == ASYNC
    if (held < 0 or hex(held) != mask or held >> steps or held.bit_count() != row["timing"].get("held_steps", 0)
            or bool(held & 1) != async_mode):
        raise ValueError("Action holds differ from timing")
    target = meta["initial_world_target"]
    if (not async_mode and target is not None) or (async_mode and (
            not isinstance(target, list) or len(target) != 58
            or not all(type(x) in (float, int) and math.isfinite(x) for x in target)
            or any(abs(math.hypot(*target[j:j+4]) - 1) > 1e-6 for j in (3, 32)))):
        raise ValueError("Inconsistent initial hold target")
    if (meta["action_dtype"] not in ("float32", "float64") or not integer(meta["length"], 1)
            or meta["length"] != block_size(case, meta) or meta["length"] > MAX_BLOCK):
        raise ValueError("Invalid trajectory layout")


def decode(case, meta, block):
    """Decode executed targets (None means native reset hold), robot states and world object poses."""
    if len(block) != block_size(case, meta) or hashlib.sha256(block).hexdigest() != meta["sha256"]:
        raise ValueError("Trajectory length or checksum mismatch")
    steps, samples, dim, objects = _dimensions(case, meta)
    fmt = "f" if meta["action_dtype"] == "float32" else "d"
    start = steps * dim * struct.calcsize("<" + fmt)
    end = start + samples * dim * 4
    held = int(meta["held_mask"], 16)
    actions = []
    previous = None
    for i, action in enumerate(_decode(block[:start], steps, dim, fmt)):
        if held >> i & 1:
            if action != (previous or (0.,) * dim):
                raise ValueError("Held target differs from previous action")
        else:
            if max(map(abs, action)) > 3.4028234663852886e38:
                raise ValueError("Action exceeds the policy interface range")
            for j in range(25, dim, 31):
                x, y, z, a, b, c = action[j:j + 6]
                norm = math.hypot(x, y, z)
                if norm < 1e-8 or math.hypot(y*c-z*b, z*a-x*c, x*b-y*a) < 1e-8 * norm:
                    raise ValueError("Invalid action rotation")
            previous = action
        actions.append(previous)
    robot = list(_decode(block[start:end], samples, dim, "f"))
    for state in robot:
        for j in range(25, dim, 31):
            a, b = state[j:j+3], state[j+3:j+6]
            if (abs(math.hypot(*a) - 1) > 1e-5 or abs(math.hypot(*b) - 1) > 1e-5
                    or abs(sum(x*y for x, y in zip(a, b))) > 1e-5):
                raise ValueError("Invalid measured wrist orientation")
    poses = list(_decode(block[end:], samples, objects, "f"))
    if any(abs(math.hypot(*pose[j+3:j+7]) - 1) > 1e-4 for pose in poses for j in range(0, objects, 7)):
        raise ValueError("Invalid object orientation")
    return actions, robot, poses
