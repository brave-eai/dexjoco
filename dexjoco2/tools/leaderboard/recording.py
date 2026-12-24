"""Reduce the exact simulator attempt after the rollout clock has stopped."""

import json
from pathlib import Path

import numpy as np

from dexjoco2_common.leaderboard.bundle import digest
from dexjoco2_common.leaderboard.trajectories import INTERVAL, TASKS, TICKS, pack
from tools.training.common.policy_contract import encode_state

from .simulation import contract_for


def capture(env, case, record):
    # The worker flushes the transition before acknowledging the step. Never
    # search by seed: both conditions and all retries share the physics seed.
    with Path(env.trace_path).open() as stream:
        return _read(map(json.loads, stream), case, record)


def _read(events, case, record):
    def take(event, step=0):
        item = next(events, None)
        if not item or item["event"] != event or item["step"] != step:
            raise ValueError(f"Missing {event} at control step {step}")
        return item

    row, ack = record["result"], record["reset"]
    task = case["task"]
    request = take("reset_requested")
    first = take("observation")["fields"]
    reset = take("reset_complete")
    settings = take("judgement")["settings"]
    if (request["task"] != task or request["seed"] != case["physics_seed"]
            or digest(reset["recipe"]) != ack["recipe_sha256"] or digest(settings) != ack["judgement_sha256"]):
        raise ValueError("Trace does not match the episode reset")
    contract = contract_for(task)
    transform = np.asarray(reset["world_from_midpoint"])
    objects, signals, measurements = TASKS[task]
    flags = signals.split()
    fields = flags + measurements.split()
    actions, states, poses, frames = [], [], [], []
    last = row["elapsed_ticks"]

    def sample(tick, obs):
        if task == "fold_glasses":
            # This task exposes angles and the case-relative centre, but no discrete flags.
            angles = np.asarray(obs["temple_angles_degrees"])
            centre = np.asarray(obs["glasses_com_in_case"])
            clearance = np.minimum(centre - settings["inner_min"], settings["inner_max"] - centre)
            obs.update(temples_folded=(np.abs(angles - settings["fold_target_degrees"]) <=
                                       settings["fold_tolerance_degrees"] + 1e-6).tolist(),
                       glasses_inside=bool(np.all(clearance >= -settings["containment_tolerance"])),
                       case_closed=abs(obs["lid_angle_degrees"]) <= settings["lid_closed_tolerance_degrees"] + 1e-6)
        if tick % INTERVAL and tick != last and all(obs[k] == frames[-1][k] for k in flags):
            return
        frames.append(dict(tick=tick, **{k: obs[k] for k in fields}))
        states.append(encode_state(obs["wrist_pose"], obs["robot_joint_position"], contract, transform).tolist())
        poses.append(np.asarray(obs["object_pose"]).reshape(objects * 7).tolist())

    sample(0, first)
    held = 0
    initial = None
    steps = (last + TICKS - 1) // TICKS
    timeline = record.get("timeline")
    for i in range(steps):
        action = take("policy_action", i + 1)["action"]
        physics = take("physics_request", i + 1)
        obs = take("observation", i + 1)["fields"]
        final = i + 1 == steps
        done = final and row["termination_reason"] != "debug_truncation"
        transition = take("episode_end" if done else "transition", i + 1)
        tick = min(last, (i + 1) * TICKS)
        if (physics["physics_tick"] != i * TICKS or transition["physics_steps"] != tick - i * TICKS
                or transition["success"] != (final and row["outcome"] == "success")):
            raise ValueError("Trace does not match the reported outcome or time")
        if timeline and timeline["steps"][i] is None:
            held |= 1 << i
        if action is None:
            if not i:
                initial = physics["world_action"]
            if not held & (1 << i) or physics["world_action"] != initial:
                raise ValueError("Unexpected reset target in action trace")
            action = [0.] * contract["dim"]
        actions.append(action)
        sample(tick, obs)
    if next(events, None) is not None:
        raise ValueError("Unexpected trailing simulator events")
    return pack(actions, states, poses, frames, held, initial, reset, record, settings["object_pose_paths"])
