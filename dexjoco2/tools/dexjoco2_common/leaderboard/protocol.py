"""Framework-neutral leaderboard policy messages, tensor descriptors and timing model.

All policy messages are JSON objects. Observation data travels as separate raw
buffers in the declared order. Transport and process management belong to the
evaluator. No simulator, policy framework or numerical library is required here.
"""

import math

from .bundle import CONTROL_HZ, HZ, RULES, PROTOCOL, canonical

ASYNC = "real_time_async"
ASYNC_SETTINGS = dict(clock="measured_monotonic_ns", concurrency=1, min_delay_steps=1,
                      observations="latest", tactile_windows=8, max_parts=64,
                      replan_ratio=0.8, chunk_origin="observation_step", single_action_origin="ready_step",
                      overlap="linear_so3",
                      idle="stop_process_group", reset="reuse_process")
ASYNC_FRESH_SETTINGS = dict(ASYNC_SETTINGS, reset="new_process")


def validate_async_settings(settings):
    if canonical(settings) not in (canonical(ASYNC_SETTINGS), canonical(ASYNC_FRESH_SETTINGS)):
        raise ValueError("Unexpected Async scheduling settings")


def integer(value, minimum=0):
    return type(value) is int and value >= minimum


def tactile_rates(finger_wrench=RULES["tactile_default_hz"], deform_map=RULES["tactile_default_hz"]):
    """Use the default rate unless a modality is explicitly disabled with None."""
    selected = {}
    for key, value in (("finger_wrench", finger_wrench), ("deform_map", deform_map)):
        if value is not None:
            if not integer(value) or value not in RULES["tactile_hz"][key]:
                raise ValueError(f"Unsupported {key} frequency: {value!r}")
            selected[key] = value
    return selected


def validate_rates(rates):
    if (not isinstance(rates, dict) or rates.keys() - RULES["tactile_hz"].keys()
            or tactile_rates(rates.get("finger_wrench"), rates.get("deform_map")) != rates):
        raise ValueError("Expected an object of enabled tactile frequencies")


def earliest_step(observation_step, latency_ns, *, queued_ns=0):
    """First causal Async boundary. Never double count waits included in latency."""
    if not all(integer(n) for n in (observation_step, latency_ns, queued_ns)):
        raise ValueError("Expected nonnegative integer steps and nanoseconds")
    steps = ((queued_ns + latency_ns) * CONTROL_HZ + 999_999_999) // 1_000_000_000
    return observation_step + max(1, steps)


def sample_ticks(step, hz):
    """Right-closed causal history. None denotes zero padding before reset."""
    if not integer(step) or not integer(hz) or hz not in RULES["tactile_hz"]["finger_wrench"]:
        raise ValueError("Invalid observation step or sampling frequency")
    end = step * (HZ // CONTROL_HZ)
    return [tick if tick >= 0 else None
            for tick in range(end - HZ // CONTROL_HZ + HZ // hz, end + 1, HZ // hz)]


def deform_options(rates, deform=None):
    """Declare the sample representation independently of lossless wire compression."""
    if "deform_map" not in rates and deform is None:
        return {}
    if deform is None:
        deform = dict(encoding=RULES["deform_default_encoding"], compression="none")
    if ("deform_map" not in rates or not isinstance(deform, dict)
            or deform.keys() != {"encoding", "compression"}
            or not isinstance(deform["encoding"], str) or deform["encoding"] not in RULES["deform_encodings"]
            or deform["compression"] not in ("none", "lz4")):
        raise ValueError("Unsupported deformation map format")
    return {"deform_format": dict(deform)}


def reset_message(case, session, rates, *, deform=None):
    """Allowlist public fields. The evaluator supplies a fresh opaque session token."""
    validate_rates(rates)
    if not isinstance(session, str) or not session.strip():
        raise ValueError("Missing policy session")
    sides = RULES["sides"][:1 if case["operation_mode"] == "single_right" else 2]
    return dict(protocol=PROTOCOL, type="reset", session=session, mode=case["mode"],
                instruction=case["instruction"], policy_seed=case["policy_seed"],
                sides=sides, cameras=list(case["cameras"]), tactile_hz=dict(rates),
                **deform_options(rates, deform))


def observation_header(reset, step, *, windows=1):
    asynchronous = reset["mode"] == ASYNC
    limit = ASYNC_SETTINGS["tactile_windows"] if asynchronous and reset["tactile_hz"] else 1
    if not integer(step) or not integer(windows, 1) or windows > min(limit, max(1, step)):
        raise ValueError("Invalid observation step")
    sides = len(reset["sides"])
    buffers = []

    def tensor(name, dtype, *shape):
        buffers.append(dict(name=name, dtype=dtype, shape=list(shape)))

    tensor("proprioception", "<f4", sides, 31)
    for camera in reset["cameras"]:
        tensor(camera, "u1", *RULES["rgb_shape_hwc"])
    history = {}
    for sensor, hz in sorted(reset["tactile_hz"].items()):
        history[sensor] = [tick for k in range(step - windows + 1, step + 1) for tick in sample_ticks(k, hz)]
        frames = len(history[sensor])
        tail = [6] if sensor == "finger_wrench" else RULES["deform_shape_hw"]
        if sensor == "deform_map":
            fmt = reset["deform_format"]
            encoding = RULES["deform_encodings"][fmt["encoding"]]
            tensor(sensor, encoding["dtype"], frames, sides, 5, *tail)
            buffers[-1].update(encoding=fmt["encoding"], unit=encoding["unit"], wire_compression=fmt["compression"])
        else:
            tensor(sensor, "<f4", frames, sides, 5, *tail)
        tensor(sensor + "_fresh", "u1", frames, sides, 5)
        if windows > 1:
            # Each window stays a separate wire frame, including independently compressed maps.
            for spec in buffers[-2:]:
                spec["wire_blocks"] = windows
    return dict(protocol=PROTOCOL, type="observation", session=reset["session"], step=step,
                physics_tick=step * (HZ // CONTROL_HZ), sample_ticks=history,
                sample_valid={key: [t is not None for t in ticks] for key, ticks in history.items()},
                buffers=buffers, **({"tactile_windows": windows} if asynchronous else {}))


def wire_blocks(spec):
    count = spec.get("wire_blocks", 1)
    if count == 1:
        yield spec
    else:
        frames, *tail = spec["shape"]
        for _ in range(count):
            yield dict(spec, shape=[frames // count, *tail])


def block_size(spec):
    return math.prod(spec["shape"]) * (4 if spec["dtype"] == "<f4" else 1)


def wire_limit(spec):
    size = block_size(spec)
    return size + size // 255 + 20 if spec.get("wire_compression") == "lz4" else size


def validate_payload(spec, data):
    size = block_size(spec)
    view = memoryview(data).cast("B")
    if spec.get("wire_compression") == "lz4":
        # numcodecs.LZ4 prefixes each independent block with the decoded little-endian size.
        if not 4 < len(view) <= wire_limit(spec) or int.from_bytes(view[:4], "little") != size:
            raise ValueError("Invalid compressed observation size")
    elif len(view) != size:
        raise ValueError(f"Wrong byte count for {spec['name']}")


def validate_observation(reset, header, buffers):
    expected = observation_header(reset, header.get("step"), windows=header.get("tactile_windows", 1))
    if canonical(header) != canonical(expected):
        raise ValueError("Unexpected observation fields or tensor layout")
    blocks = (block for spec in expected["buffers"] for block in wire_blocks(spec))
    for spec, data in zip(blocks, buffers, strict=True):
        validate_payload(spec, data)


def validate_action(reset, message, observation_step):
    """One step, a contiguous chunk or a revision of a previous chunk."""
    keys = {"protocol", "type", "session", "observation_step", "target_step", "revision", "actions"}
    if (not isinstance(message, dict) or message.keys() != keys or message["protocol"] != PROTOCOL
            or message["type"] != "action" or message["session"] != reset["session"]
            or not integer(message["observation_step"]) or message["observation_step"] != observation_step
            or not (integer(message["target_step"], observation_step)
                    or reset["mode"] == ASYNC and message["target_step"] is None)
            or not integer(message["revision"])):
        raise ValueError("Invalid action envelope or stale session")
    actions = message["actions"]
    if not isinstance(actions, list) or not actions:
        raise ValueError("Expected a nonempty action chunk")
    for action in actions:
        if (not isinstance(action, list) or len(action) != 31 * len(reset["sides"])
                or any(type(n) not in (int, float) or not -3.4028234663852886e38 <= n <= 3.4028234663852886e38
                       for n in action)):
            raise ValueError("Expected finite hand and wrist targets for each active side")
        for i in range(25, len(action), 31):
            x, y, z, a, b, c = action[i:i + 6]
            norm = math.hypot(x, y, z)
            # The orthogonal component of the second column has norm |u × v| / |u|.
            if norm < 1e-8 or math.hypot(y*c - z*b, z*a - x*c, x*b - y*a) < 1e-8 * norm:
                raise ValueError("Degenerate wrist rotation columns")


def end_message(reset):
    return dict(protocol=PROTOCOL, type="end", session=reset["session"])
