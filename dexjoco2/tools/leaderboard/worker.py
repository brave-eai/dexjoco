"""Trusted simulator entry point. No demonstration dataset or policy imports."""

from importlib.metadata import version

import numpy as np

from dexjoco2_common.leaderboard.bundle import HZ, RULES, digest, load_catalog, load_fixtures
from dexjoco2_common.leaderboard.freeze import resource_lock
from tools.training.common.policy_contract import signature
from tools.training.common.sim import sim_worker


class Fixture:
    def __init__(self, name, expected_digest):
        from dexjoco2.control.actions import active_sides_for_mode
        from dexjoco2.data.initialization import validate_prelude
        from dexjoco2.data.schema import training_metadata
        from dexjoco2.paths import resource_root, source_root

        catalog, self.suite = load_catalog()
        task = catalog["tasks"][name]
        if expected_digest != task["fixture_sha256"]:
            raise ValueError("Unexpected reset fixture")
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
        if (version("isaacsim") not in (RULES["isaacsim"], RULES["isaacsim"] + ".0")
                or version("isaaclab") != RULES["isaaclab"]
                or self.physics_hz != HZ
                or not np.isclose(runtime.world.get_physics_dt(), 1 / HZ, rtol=0, atol=1e-9)):
            raise ValueError("Unexpected native simulator version or timestep")


def describe(env):
    fixture = env.episode
    recorded = fixture.metadata["camera_configuration"]["cameras"]
    live = env.cameras.metadata()["camera_configuration"]["cameras"]
    for name, camera in recorded.items():
        pose = "local_to_world" if name == "ego" else "local_to_parent"
        for key in (pose, "intrinsic_matrix", "clipping_range"):
            if not np.allclose(camera[key], live[name][key], atol=1e-6, rtol=1e-6):
                raise ValueError(f"Unexpected {name} calibration: {key}")
    if env.session.cycle_steps * fixture.fps != HZ or env.randomization.metadata["enabled"]:
        raise ValueError("Unexpected control ratio or visual randomization")
    return dict(suite_sha256=fixture.suite, fixture_sha256=fixture.fixture_digest,
                initialization=env.initialization, signature=signature(env.contract),
                physics_hz=int(fixture.physics_hz), sides=list(env.active_sides),
                cameras=env.contract["cameras"], tactile_method=env.tactile_method,
                tactile_hz={k: int(fixture.fps) for k in env.tactile_modalities})


if __name__ == "__main__":
    sim_worker.main(episode_reader=Fixture, describe=describe)
