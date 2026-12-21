"""Bind one pinned leaderboard task to a trusted Isaac subprocess."""

import os
from pathlib import Path

import numpy as np

from dexjoco2_common.leaderboard.bundle import CONTROL_HZ, HZ, RULES, canonical, load_catalog
from tools.training.common.policy_contract import (
    HAND_FIRST, MIDPOINT_FRAME, MODES, ROTATION, WRENCH_CONVENTION, signature, wrist_names,
)
from tools.training.common.sim.envhub import IsaacProcessEnv

ROOT = Path(__file__).resolve().parents[2]
TICKS = HZ // CONTROL_HZ


def contract_for(name):
    catalog, _ = load_catalog()
    task = catalog["tasks"][name]
    mode = task["operation_mode"]
    sides = list(MODES[mode])
    names = [key for side in sides for key in catalog["hand_joint_names"][side] + wrist_names(side)]
    height, width, channels = RULES["rgb_shape_hwc"]
    if MIDPOINT_FRAME != RULES["pose_frame"] or any(RULES[k] != v for k, v in WRENCH_CONVENTION.items()):
        raise ValueError("Simulator conventions differ from the leaderboard")
    contract = dict(task=name, instruction=task["instruction"], control_mode=mode, sides=sides,
                    state_layout=HAND_FIRST, action_frame=MIDPOINT_FRAME, rotation=ROTATION,
                    feature_names={"observation.state": names, "action": names},
                    dim=len(names), fps=CONTROL_HZ, cameras=task["cameras"],
                    image_shapes={c: [channels, height, width] for c in task["cameras"]},
                    tactile=dict(depth_unit="mm", fingers=RULES["fingers"], finger_wrench=WRENCH_CONVENTION))
    contract["signature"] = signature(contract)
    return contract


def validate_worker(desc, case, rates):
    contract = contract_for(case["task"])
    expected = dict(suite_sha256=case["suite_sha256"], fixture_sha256=case["fixture_sha256"],
                    initialization=case["initialization"], signature=contract["signature"],
                    physics_hz=HZ, tactile_hz=rates, cameras=case["cameras"],
                    sides=contract["sides"], tactile_method=RULES["tactile_method"])
    # Fixture metadata may encode 30 Hz as a float. Compare the rate numerically.
    if not isinstance(desc, dict) or desc.get("fps") != CONTROL_HZ:
        raise ValueError("Missing worker descriptor or incorrect control frequency")
    required = dict(effective=expected, action_dim=contract["dim"],
                    task_description=case["instruction"], episode_steps=case["limit_ticks"] // TICKS)
    for key, value in required.items():
        if canonical(desc.get(key)) != canonical(value):
            raise ValueError(f"Worker configuration differs from the selected case: {key}")


def open_worker(case, rates, *, interpreter, directory, socket_dir, device, cancel, timeout):
    if case["condition"] != "standard" or case["mode"] != "sync":
        raise ValueError("Only standard Sync is connected to Isaac")
    if any(hz != CONTROL_HZ for hz in rates.values()):
        raise ValueError("The Sync worker currently delivers one sample per step")
    pythonpath = os.pathsep.join(str(p) for p in (ROOT / "tools", ROOT / "src", ROOT))
    env = IsaacProcessEnv(
        contract=contract_for(case["task"]), reset_episode=case["fixture_sha256"],
        initialization=case["initialization"], tactile_modalities=sorted(rates),
        max_steps=None, ipc_dir=directory, socket_dir=socket_dir, device=device, cpu_ids=None,
        worker_command=["env", f"PYTHONPATH={pythonpath}", str(interpreter)],
        worker_module="tools.leaderboard.worker", timeout=timeout, cancel=cancel,
        kit_args="--/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false",
        trace_root=directory / "traces",
    )
    try:
        validate_worker(env.descriptor, case, rates)
    except BaseException:
        env.close()
        raise
    return env


def public_buffers(reset, obs):
    """Create exactly the ordered public buffers, never serialize the worker dict."""
    sides = reset["sides"]
    state = obs["agent_pos"]
    if state.shape != (31 * len(sides),) or state.dtype != np.float32 or not np.isfinite(state).all():
        raise ValueError("Invalid measured state")
    arrays = [state]
    for camera in reset["cameras"]:
        image = obs["pixels"][camera]
        if list(image.shape) != RULES["rgb_shape_hwc"] or image.dtype != np.uint8:
            raise ValueError("Invalid camera buffer")
        arrays.append(image)
    for sensor in sorted(reset["tactile_hz"]):
        if sensor == "finger_wrench":
            samples = np.stack([obs[f"finger_wrench.{s}"] for s in sides])
            shape = (len(sides), 5, 6)
        else:
            samples = np.stack([[obs[f"tactile.{s}.{f}"] for f in RULES["fingers"]] for s in sides])
            shape = (len(sides), 5, *RULES["deform_shape_hw"])
        fresh = obs["contact_report_fresh"]
        if (samples.shape != shape or samples.dtype != np.float32 or not np.isfinite(samples).all()
                or fresh.shape != (len(sides), 5) or fresh.dtype != np.bool_):
            raise ValueError("Invalid tactile sample")
        arrays.extend([samples, fresh.astype("u1")])
    return [memoryview(np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("<"))).cast("B") for a in arrays]
