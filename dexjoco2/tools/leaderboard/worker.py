"""Trusted simulator entry point. No demonstration dataset or policy imports."""

from contextlib import contextmanager
import fcntl
from importlib.metadata import version
from itertools import count
import os
from pathlib import Path
import re
import sys
import time

import numpy as np

from dexjoco2_common.leaderboard.bundle import HZ, RULES, digest, load_catalog, load_fixtures
from dexjoco2_common.leaderboard.freeze import resource_lock
from tools.training.common.policy_contract import signature
from tools.training.common.sim import sim_worker
from tools.training.common.sim.seed_trace import SimulatorFault, plain, stage
from tools.leaderboard.tactile import TactileWindow


@contextmanager
def worker_cache():
    """Lease the first idle persistent cache across all local evaluations."""
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    if not base.is_absolute():
        base = Path.home() / ".cache"
    for index in count():
        slot = base / "dexjoco2" / "leaderboard" / f"slot-{index}"
        slot.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Keep the lock inode in place. Even an abruptly killed worker releases its lock.
        with (slot / ".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            for name in ("kit", "warp", "cuda", "xdg"):
                (slot / name).mkdir(exist_ok=True)
            yield slot
            return


class Fixture:
    def __init__(self, name, options):
        from dexjoco2.control.actions import active_sides_for_mode
        from dexjoco2.data.initialization import validate_prelude
        from dexjoco2.data.schema import training_metadata
        from dexjoco2.paths import resource_root, source_root

        catalog, self.suite = load_catalog()
        task = catalog["tasks"][name]
        if options["fixture_sha256"] != task["fixture_sha256"]:
            raise ValueError("Unexpected reset fixture")
        self.visual_seed = options["visual_seed"]
        self.tactile_hz = options["tactile_hz"]
        self.deform = options.get("deform_format")
        data = load_fixtures(catalog)[name]
        self.fixture_digest = digest(data)
        self.metadata = dict(data["metadata"], time_limit=task["limit_s"])
        if self.metadata["task_name"] != name or self.metadata["episode_id"] != task["fixture_id"]:
            raise ValueError("Fixture does not match selected task")
        self.initialization = {k: np.array(v) for k, v in data["initialization"].items()}
        self.active_sides = active_sides_for_mode(self.metadata["operation_mode"])
        self.physics_hz = self.metadata["physics_hz"]
        self.fps = self.metadata["data_fps"]
        validate_prelude(self.initialization, active_sides=self.active_sides)
        native = training_metadata()
        if (native["hand_joint_names"] != catalog["hand_joint_names"]
                or native["request_controller"] != self.metadata["request_controller"]):
            raise ValueError("Native controller or joint order changed")
        if source_root() != resource_root() or resource_lock(resource_root()) != catalog["resources"]:
            raise ValueError("Native code or assets differ from the frozen evaluation resources")

    def prelude_requests(self):
        from dexjoco2.data.initialization import iter_prelude

        return iter_prelude(self.initialization)

    def check_configuration(self, runtime, task):
        if task.tactile is not None and (task.tactile.depth_enabled != ("deform_map" in self.tactile_hz)
                                         or task.tactile.device != runtime.tactile_device):
            raise ValueError("Unexpected tactile device or depth query settings")
        if (version("isaacsim") not in (RULES["isaacsim"], RULES["isaacsim"] + ".0")
                or version("isaaclab") != RULES["isaaclab"]
                or self.physics_hz != HZ
                or not np.isclose(runtime.world.get_physics_dt(), 1 / HZ, rtol=0, atol=1e-9)):
            raise ValueError("Unexpected native simulator version or timestep")

    def reset_metadata(self, env):
        """Snapshot the physical recipe and live judgement settings before policy control."""
        metadata = plain(env.native_task.collection_metadata())
        metadata.pop("reset_index", None)
        if env.seed_trace is not None:
            env.seed_trace.write("judgement", settings=metadata)
        return dict(seed=env._reset_seed_used, steps=env._max_episode_steps,
                    recipe_sha256=digest(plain(env.reset_recipe)), judgement_sha256=digest(metadata))


def describe(env):
    fixture = env.episode
    recorded = fixture.metadata["camera_configuration"]["cameras"]
    live = env.cameras.metadata()["camera_configuration"]["cameras"]
    visual = env.randomization.metadata
    randomized = fixture.visual_seed is not None
    if (visual["seed"] != fixture.visual_seed or visual["enabled"] != randomized
            or set(visual["kinds"]) != set(RULES["visual_randomizers"])
            or any(k["enabled"] != randomized for k in visual["kinds"].values())):
        raise ValueError("Unexpected visual randomization settings")
    applied = {item["camera"]: item["applied"] for item in visual["kinds"]["camera"]["selections"]}
    if set(applied) != (set(recorded) if randomized else set()):
        raise ValueError("Unexpected randomized camera set")
    for name, camera in recorded.items():
        pose = "local_to_world" if name == "ego" else "local_to_parent"
        camera = dict(camera, **applied.get(name, {}))
        for key in (pose, "intrinsic_matrix", "clipping_range"):
            if not np.allclose(camera[key], live[name][key], atol=1e-6, rtol=1e-6):
                raise ValueError(f"Unexpected {name} calibration: {key}")
    if env.session.cycle_steps * fixture.fps != HZ or set(fixture.tactile_hz) != set(env.tactile_modalities):
        raise ValueError("Unexpected control ratio or tactile streams")
    env.tactile_window = TactileWindow(fixture.tactile_hz, env.active_sides, deform=fixture.deform)
    return dict(suite_sha256=fixture.suite, fixture_sha256=fixture.fixture_digest,
                initialization=env.initialization, signature=signature(env.contract),
                physics_hz=int(fixture.physics_hz), sides=list(env.active_sides),
                cameras=env.contract["cameras"], tactile_method=env.tactile_method,
                tactile_hz=env.tactile_window.rates, visual_seed=visual["seed"], **env.tactile_window.format)


def wait_for_renderer():
    # Kit 5.1 can finish its 60-frame viewport wait before cold shader compilation
    # completes. The parent enforces the startup deadline. No task world exists yet.
    from tools.training.common.sim.dexjoco_env import _app

    stage("renderer_startup")
    app = _app()
    from omni.kit.viewport.utility import get_active_viewport

    while app.is_running():
        viewport = get_active_viewport()
        if viewport is not None and viewport.frame_info.get("viewport_handle") is not None:
            return
        app.update()
        time.sleep(0.02)
    raise SimulatorFault("Isaac Sim closed during renderer startup")


def main():
    with worker_cache() as slot:
        print(f"ISAAC_CACHE {slot}", flush=True)
        os.environ.update(WARP_CACHE_PATH=str(slot / "warp"), CUDA_CACHE_PATH=str(slot / "cuda"),
                          XDG_CACHE_HOME=str(slot / "xdg"))
        # A parent-supplied shared portable root must not override the worker's lease.
        args = os.environ.get("DEXJOCO2_KIT_ARGS", "")
        os.environ["DEXJOCO2_KIT_ARGS"] = re.sub(r"(?<!\S)--portable-root(?:=|\s+)\S+", "", args)

        def read_fixture(name, options):
            # IPC arguments have been consumed. Kit reads argv directly, whereas
            # Isaac Lab splits kit_args on whitespace, including inside paths.
            sys.argv[1:] = ["--portable-root", str(slot / "kit")]
            fixture = Fixture(name, options)
            wait_for_renderer()
            return fixture

        sim_worker.main(episode_reader=read_fixture, describe=describe)


if __name__ == "__main__":
    main()
