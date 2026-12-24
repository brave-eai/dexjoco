"""Bind one pinned leaderboard task to a trusted Isaac subprocess."""

import os
from pathlib import Path
import re
import signal

import numpy as np

from dexjoco2_common.leaderboard.bundle import CONTROL_HZ, HZ, RULES, canonical, load_catalog
from dexjoco2_common.leaderboard.protocol import deform_options
from tools.training.common.policy_contract import (
    HAND_FIRST, MIDPOINT_FRAME, MODES, ROTATION, WRENCH_CONVENTION, signature, wrist_names,
)
from tools.training.common.sim.envhub import IsaacProcessEnv

ROOT = Path(__file__).resolve().parents[2]
TICKS = HZ // CONTROL_HZ


def fault_reason(exc, phase, returncode, log):
    """Prefer specific simulator evidence over a subsequent IPC failure."""
    lines = [str(exc)]
    try:
        with log.open(errors="replace") as stream:
            for line in stream:
                if "[previous crash]" not in line and "[Info]" not in line:
                    lines.append(line)
    except OSError:
        pass
    text = "\n".join(lines).lower()
    if re.search(r"out of gpu memory|cuda out of memory|cuda_error_out_of_memory|error_out_of_device_memory", text):
        return "gpu_oom"
    if any("cache" in line and "forking" not in line and
           re.search(r"(?:failed to|cannot|unable to|could not) (?:acquire .*lock|lock)|"
                     r"database is locked|lock contention|lock already held|fileexistserror:.*\.lock", line)
           for line in text.splitlines()):
        return "cache_conflict"
    if re.search(r"invalid task physics|invalidmeasuredpose|\[error\].*physx.*(?:invalid pose|non-finite|nan\b)", text):
        return "physics_error"
    if phase == "startup" and isinstance(exc, TimeoutError):
        return "startup_timeout"
    # Startup cleanup itself may have sent SIGTERM or SIGKILL.
    if (returncode in (-signal.SIGSEGV, -signal.SIGABRT, -signal.SIGBUS, -signal.SIGILL, -signal.SIGFPE)
            or re.search(r"fatal python error:|\[fatal\]|segmentation fault|core dumped", text)):
        return "worker_crash"
    return "unknown"


class LeaderboardEnv(IsaacProcessEnv):
    @property
    def trace_path(self):
        return self._context["trace_path"]

    def _save_failure(self, exc):
        if not self._failure_saved:
            code = self._worker.poll() if self._worker is not None else None
            reason = fault_reason(exc, self._context["phase"], code, self.log_path)
            self._context["fault_reason"] = exc.fault_reason = reason
        super()._save_failure(exc)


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


def validate_worker(desc, case, rates, *, deform=None):
    contract = contract_for(case["task"])
    expected = dict(suite_sha256=case["suite_sha256"], fixture_sha256=case["fixture_sha256"],
                    initialization=case["initialization"], signature=contract["signature"],
                    physics_hz=HZ, tactile_hz=rates, cameras=case["cameras"], visual_seed=case["visual_seed"],
                    sides=contract["sides"], tactile_method=RULES["tactile_method"], **deform_options(rates, deform))
    # Fixture metadata may encode 30 Hz as a float. Compare the rate numerically.
    if not isinstance(desc, dict) or desc.get("fps") != CONTROL_HZ:
        raise ValueError("Missing worker descriptor or incorrect control frequency")
    required = dict(effective=expected, action_dim=contract["dim"],
                    task_description=contract["instruction"], episode_steps=case["limit_ticks"] // TICKS)
    for key, value in required.items():
        if canonical(desc.get(key)) != canonical(value):
            raise ValueError(f"Worker configuration differs from the selected case: {key}")


def open_worker(case, rates, *, interpreter, directory, socket_dir, device, cancel, timeout, deform=None, on_log=None,
                pending_exits=None):
    if case["mode"] not in RULES["modes"]:
        raise ValueError("Unsupported execution mode")
    pythonpath = os.pathsep.join(str(p) for p in (ROOT / "tools", ROOT / "src", ROOT))
    env = LeaderboardEnv(
        contract=contract_for(case["task"]),
        reset_episode=dict(fixture_sha256=case["fixture_sha256"], visual_seed=case["visual_seed"],
                           tactile_hz=rates, **deform_options(rates, deform)),
        initialization=case["initialization"], tactile_modalities=sorted(rates),
        max_steps=None, ipc_dir=directory, socket_dir=socket_dir, device=device, cpu_ids=None,
        worker_command=["env", f"PYTHONPATH={pythonpath}", str(interpreter)],
        worker_module="tools.leaderboard.worker", timeout=timeout, cancel=cancel,
        kit_args="--/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false",
        trace_root=directory / "traces", on_worker_log=on_log, pending_exits=pending_exits,
    )
    try:
        validate_worker(env.descriptor, case, rates, deform=deform)
    except BaseException:
        env.close()
        raise
    return env


def public_buffers(reset, obs):
    """Create exactly the ordered public buffers, never serialize the worker dict."""
    sides = reset["sides"]
    if "agent_pos" not in obs or not set(reset["cameras"]) <= obs.get("pixels", {}).keys():
        raise ValueError("Missing camera or state")
    state = obs["agent_pos"]
    if state.shape != (31 * len(sides),) or state.dtype != np.float32 or not np.isfinite(state).all():
        raise ValueError("Invalid measured state")
    arrays = [state]
    for camera in reset["cameras"]:
        image = obs["pixels"][camera]
        if list(image.shape) != RULES["rgb_shape_hwc"] or image.dtype != np.uint8:
            raise ValueError("Invalid camera buffer")
        arrays.append(image)
    for sensor, hz in sorted(reset["tactile_hz"].items()):
        if sensor not in obs or sensor + "_fresh" not in obs:
            raise ValueError(f"Missing {sensor} or its freshness mask")
        samples, fresh = obs[sensor], obs[sensor + "_fresh"]
        prefix = (hz // CONTROL_HZ, len(sides), 5)
        shape = (*prefix, 6) if sensor == "finger_wrench" else (*prefix, *RULES["deform_shape_hw"])
        fmt = reset["deform_format"] if sensor == "deform_map" else {}
        if fmt.get("compression") == "lz4":
            valid = samples.ndim == 1 and samples.dtype == np.uint8
        else:
            dtype = RULES["deform_encodings"][fmt["encoding"]]["dtype"] if fmt else "<f4"
            valid = samples.shape == shape and samples.dtype == np.dtype(dtype) and np.isfinite(samples).all()
        if not valid or fresh.shape != prefix or fresh.dtype != np.bool_:
            raise ValueError("Invalid tactile sample")
        arrays.extend([samples, fresh.astype("u1")])
    return [memoryview(np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("<"))).cast("B") for a in arrays]
