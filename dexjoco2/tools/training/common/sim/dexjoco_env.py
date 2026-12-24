"""Gymnasium bridge for the current DexJoCo2 Isaac Sim task implementation.

Import this module before launching Isaac Sim. Simulator modules are imported only
inside _build(), after AppLauncher has started Kit.
"""

from __future__ import annotations

import atexit
import copy
import math
import os
import warnings
from types import SimpleNamespace
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from tools.training.common.sim.seed_trace import SimulatorFault, stage
from tools.training.common.policy_contract import (
    FINGERS, MODES, TACMAP_ENCODING, TACTILE_SHAPE, WRENCH_SHAPE, encode_state,
    tactile_features, tactile_metadata, validate_contract, validate_tactile_metadata,
)


_APP = None
_SCENE_ACTIVE = False


def _app():
    global _APP
    if _APP is None:
        from isaaclab.app import AppLauncher
        from dexjoco2.simulation.cameras import dataset_app_options

        args = SimpleNamespace(
            headless=True,
            rendering_mode="quality",
            device=os.getenv("DEXJOCO2_SIM_DEVICE", "cuda:0"),
            kit_args=os.environ.get("DEXJOCO2_KIT_ARGS", ""),
        )
        _APP = AppLauncher(dataset_app_options(args)).app
        atexit.register(_close_app)
    return _APP


def _close_app():
    global _APP
    if _APP is not None:
        app, _APP = _APP, None
        app.close()


def read_episode(task_name: str, reset_episode: str):
    from dexjoco2.data.episode_reader import ReplayEpisode, episode_paths
    from dexjoco2.tasks import load_task_config

    paths = episode_paths(reset_episode)
    if len(paths) != 1:
        raise ValueError("reset_episode must identify one published episode")
    config = load_task_config(task_name)
    return ReplayEpisode(
        paths[0],
        task_name,
        task_fields=config.DATA_FIELDS,
        comparison_fields=tuple(config.REPLAY_TOLERANCES),
    )


def execution_fixture(episode, sides):
    """Describe preparation and rollout with the same active arms for native replay."""
    if tuple(sides) == tuple(episode.active_sides):
        return episode
    if tuple(sides) != ("right",):
        raise ValueError(f"Unsupported recorded operation mode for {sides}")
    fixture = copy.copy(episode)
    fixture.metadata = dict(episode.metadata, operation_mode="single_right")
    fixture.active_sides = tuple(sides)
    updates = episode.initialization["request_arm_update"].copy()
    updates[:, 1] = False
    fixture.initialization = dict(episode.initialization, request_arm_update=updates)
    return fixture


def prepare_after_reset(session, episode, task):
    """Apply the fixture's engagement requests after the sampled scene reset."""
    session.active_sides = tuple(episode.active_sides)
    for hand in session.controllers.values():
        hand.targets.positions[:] = hand.robot.get_applied_action().joint_positions
    session.runtime.world.play()
    session.initialize_inactive_arms()
    for side in session.active_sides:
        session.controllers[side].begin_engagement()
        session.arms[side].begin_engagement()
    times = []
    for request in episode.prelude_requests():
        times.append(float(session.runtime.world.current_time))
        task.update(render=False, before_step=lambda _, r=request: session.apply_request(r))
    session.initialization = dict(episode.initialization, request_sim_time=np.asarray(times))
    session.reset_clock()
    session.runtime.sync_render_pose()


def tactile_observation(fields, sides, modalities, encoding=None):
    if encoding not in (None, "mm", TACMAP_ENCODING):
        raise ValueError(f"Unsupported tactile encoding {encoding!r}")
    sensor_fields = tactile_features(sides, modalities)
    result = {}
    for field, shape in (("tactile", (len(FINGERS), *TACTILE_SHAPE)), ("finger_wrench", WRENCH_SHAPE)):
        keys = [key for key in sensor_fields if key.startswith(f"observation.{field}.")]
        if not keys:
            continue
        samples = fields[field]
        if samples.dtype != np.float32 or samples.shape != (2, *shape) or not np.isfinite(samples).all():
            raise ValueError(f"Expected bilateral finite float32 {field} of shape {(2, *shape)}")
        if field == "tactile" and encoding == TACMAP_ENCODING:
            from dexjoco2_common.tacmap_image import tacmap_image
            if samples.min() < 0 or samples.max() > 15.0001:
                raise ValueError("Simulated tactile depth outside [0, 15] mm")
            samples = tacmap_image(samples).astype(np.float32)
        for key in keys:
            _, _, side, *finger = key.split(".")
            sample = samples[MODES["bimanual"].index(side)]
            result[key.removeprefix("observation.")] = sample[FINGERS.index(finger[0])] if finger else sample
    return result


class UnifiedEnv(gym.Env):
    """Run one policy against a seeded task reset or a fixed demonstration start."""

    metadata = {"render_modes": ["rgb_array"]}
    render_mode = "rgb_array"

    def __init__(self, *, contract, reset_episode, initialization="task-default", max_steps=None,
                 tactile_modalities=(), episode_reader=read_episode):
        global _SCENE_ACTIVE
        from dexjoco2.tasks import TASK_MAPPING

        if _SCENE_ACTIVE:
            raise RuntimeError("Only one DexJoCo2 Isaac scene can run in a process")
        if initialization not in ("demo", "task-default"):
            raise ValueError("initialization must be demo or task-default")
        if max_steps is not None and max_steps < 1:
            raise ValueError("max_steps must be positive")
        validate_contract(contract)
        self.contract = contract
        self.task_name = self.task = contract["task"]
        self.task_description = contract["instruction"]
        self.episode = episode_reader(self.task_name, reset_episode)
        if tuple(self.episode.active_sides) != tuple(TASK_MAPPING[self.task_name].active_sides):
            raise ValueError("Episode active sides differ from task registration")
        self.active_sides = tuple(s for s in contract["sides"] if s in self.episode.active_sides)
        if (contract["control_mode"] == "bimanual"
                and bool(contract.get("inactive_left")) != ("left" not in self.active_sides)):
            raise ValueError("Inactive arm mismatch. Regenerate the dataset contract and evaluation config.")
        if not self.active_sides:
            raise ValueError("Policy and demonstration have no active side in common")
        self.episode = execution_fixture(self.episode, self.active_sides)
        if not np.isclose(self.episode.fps, contract["fps"]):
            raise ValueError("Fixture fps differs from training data")
        if self.episode.metadata.get("replay_randomization", {}).get("enabled"):
            raise ValueError("Randomized replay appearance restoration is not implemented")
        width, height = self.episode.metadata["camera_configuration"]["resolution"]
        for camera, shape in contract["image_shapes"].items():
            if camera not in ("ego", "wrist_right", "wrist_left") or tuple(shape) != (3, height, width):
                raise ValueError(f"{camera}: recorded camera configuration differs from the dataset")

        self.recording = False
        self.initialization = initialization
        self.tactile_modalities = tuple(tactile_modalities)
        validate_tactile_metadata(contract["tactile"], self.tactile_modalities)
        self.tactile_encoding = contract["tactile"].get("encoding")
        self.sensors = tactile_features(contract["sides"], self.tactile_modalities)
        self.runtime = self.native_task = self.session = None
        self.cameras = self.rendering = None
        self._closed = self._ready = False
        self._reset_seed_used = self._last_images = None
        self._max_episode_steps = math.ceil(float(self.episode.metadata.get("time_limit") or 60) * self.episode.fps)
        if max_steps is not None:
            self._max_episode_steps = min(max_steps, self._max_episode_steps)
        self.metadata = {"render_modes": ["rgb_array"], "render_fps": self.episode.fps}
        _SCENE_ACTIVE = True
        try:
            self._build()
            self._configure_spaces()
        except BaseException:
            self.close()
            raise

    def _configure_spaces(self):
        contract = self.contract
        self.observation_space = spaces.Dict(
            {
                "agent_pos": spaces.Box(-np.inf, np.inf, (contract["dim"],), np.float32),
                "pixels": spaces.Dict(
                    {
                        c: spaces.Box(0, 255, (shape[1], shape[2], 3), np.uint8)
                        for c, shape in contract["image_shapes"].items()
                    }
                ),
            }
        )
        if self.sensors:
            sensor = self.native_task.tactile.metadata
            validate_tactile_metadata(tactile_metadata(sensor), self.tactile_modalities)
            if tuple(sensor["sides"]) != MODES["bimanual"]:
                raise ValueError("Unexpected simulator tactile hand order")
            if "deform_map" in self.tactile_modalities and tuple(sensor["resolution"]) != TACTILE_SHAPE:
                raise ValueError(f"Expected deform map resolution {TACTILE_SHAPE}")
        for key, shape in self.sensors.items():
            env_key = key.removeprefix("observation.")
            low = 0 if env_key.startswith("tactile.") else -np.inf
            self.observation_space[env_key] = spaces.Box(low, np.inf, shape, np.float32)
        self.action_space = spaces.Box(-np.inf, np.inf, (contract["dim"],), np.float32)

    def _build(self) -> None:
        stage("app_launcher")
        app = _app()
        from dexjoco2.replay.cameras import camera_plan, create_replay_camera_rig
        from dexjoco2.replay.randomization import ReplayRandomization
        from dexjoco2.replay.rendering import ReplayRendering
        from dexjoco2.replay.runner import ReplaySession
        from dexjoco2.simulation.runtime import SceneRuntime
        from dexjoco2.tasks import (
            TASK_MAPPING,
            create_task_config,
            load_task,
            scene_layout_factory,
        )

        stage("load_task")
        scene, task_type = load_task(self.task_name)
        plan = camera_plan(
            self.episode,
            SimpleNamespace(camera_config="recorded", camera_width=None, camera_height=None),
        )
        # The fixture defines the initial state, camera calibration and control rate.
        visual_seed = getattr(self.episode, "visual_seed", None)
        randomization = ReplayRandomization(
            SimpleNamespace(random=visual_seed is not None, random_seed=visual_seed),
            self.task_name,
            self.episode.metadata["episode_id"],
        )
        self.randomization = randomization
        stage("scene_runtime")
        self.runtime = SceneRuntime(
            app,
            scene,
            physics_hz=self.episode.physics_hz,
            render_hz=self.episode.fps,
            task_spec=TASK_MAPPING[self.task_name],
            camera_resolution=plan.source_resolution,
            layout_factory=scene_layout_factory(scene),
            stage_setup=randomization.apply,
            tactile_device=os.getenv("DEXJOCO2_SIM_DEVICE", "cuda:0"),
            tactile_depth_enabled="deform_map" in getattr(self.episode, "tactile_hz", {"deform_map": 30}),
            layout_recipe=(
                self.episode.reset_recipe["layout"]
                if self.initialization == "demo" and self.episode.reset_recipe.get("type") == "scene_layout"
                else None
            ),
        )
        from dexjoco2.sensors.tactile_method import DEFAULT_TACTILE_METHOD, TACTILE_METHODS

        method = (self.episode.metadata.get("tactile") or {}).get("method", DEFAULT_TACTILE_METHOD)
        if method not in TACTILE_METHODS:
            warnings.warn(f"Recorded tactile method {method!r} unavailable, using {DEFAULT_TACTILE_METHOD}", stacklevel=2)
            method = DEFAULT_TACTILE_METHOD
        self.tactile_method = method
        config = create_task_config(
            self.task_name,
            enable_tactile=bool(self.sensors) or bool(self.episode.metadata.get("tactile")),
            tactile_method=method,
        )
        stage("task_constructor")
        self.native_task = task_type(self.runtime, config=config)
        if hasattr(self.native_task, "restore_replay_camera"):
            self.native_task.restore_replay_camera(self.episode.metadata)
        self.episode.check_configuration(self.runtime, self.native_task)
        stage("replay_session")
        self.session = ReplaySession(self.runtime, self.episode.fps, active_sides=self.active_sides)
        if self.initialization == "demo":
            self._restore()
        stage("camera_rig")
        self.cameras = create_replay_camera_rig(
            self.native_task,
            self.session,
            plan,
            randomization=randomization,
        )
        self.cameras.set_enabled(True)
        metadata = self.episode.metadata
        self.rendering = ReplayRendering(
            metadata.get("renderer", "rtx"),
            metadata.get("samples_per_pixel") or 64,
            updates=metadata.get("stationary_render_updates", 1),
            headless=True,
        )
        stage("world_play")
        self.runtime.world.play()

    def _restore(self):
        times = []
        self.session.restore_start(self.episode, self.native_task, on_prelude_step=times.append)
        self.session.initialization["request_sim_time"] = np.asarray(times)
        self.reset_recipe = self.episode.reset_recipe
        self.session.initialize_inactive_arms()

    def _reset_task(self, seed: int) -> None:
        from dexjoco2.robots.panda_sharpa import WristFrame

        stage("randomization")
        layout = getattr(self.runtime, "layout", None)
        if layout is None:
            self.native_task.reset()
        else:
            # Configure the scene's available samplers before the one physics
            # rebuild inside set_object_randomization. Some tasks have no physics
            # policy; workspace and relative layout still receive the rollout seed.
            physics = getattr(layout, "physics", None)
            if physics is not None:
                physics.configure(True, seed)
            layout.work_surface.configure(True, seed)
            layout.configure_relative_layout(True, seed)
            self.native_task.set_object_randomization(True, seed)

        # The episode supplies the trained policy's calibrated wrist frame,
        # while the task reset above supplies a newly sampled physical scene.
        for side, arm in self.session.arms.items():
            frame = self.episode.metadata["robot_frames"]["sides"][side]["link7_to_canonical_wrist"]
            arm.set_wrist_frame(WristFrame(np.asarray(frame, dtype=np.float64)))
            arm.wrist_calibration_source = "evaluation fixture wrist definition"

        stage("capture_recipe")
        self.reset_recipe = self.native_task.capture_reset_recipe()
        stage("prepare_after_reset")
        prepare_after_reset(self.session, self.episode, self.native_task)

    def _set_hold_targets(self):
        self._held_action = np.stack(
            [
                np.r_[
                    self.session.arms[s].requested_action,
                    self.session.controllers[s].targets.positions[
                        self.session.controllers[s].targets.hand_indices
                    ],
                ]
                for s in ("right", "left")
            ]
        ).astype(np.float64)

    def reset(self, *, seed=None, options=None):
        self._world_from_center = None
        super().reset(seed=seed)
        if self._closed or options:
            raise ValueError("Cannot reset closed env or pass reset options")
        if self.initialization == "demo":
            self._restore()
            self.runtime.world.play()
        else:
            self._reset_seed_used = int(seed) if seed is not None else int(self.np_random.integers(0, 2**32, dtype=np.uint32))
            self._reset_task(self._reset_seed_used)
        self._set_hold_targets()
        self._row = self.last_executed_steps = 0
        self._finished = False
        self._ready = True
        stage("initial_observation")
        return self._observation(), self._info()

    def _policy_frame(self):
        from tools.training.common.policy_contract import MIDPOINT_FRAME
        from tools.training.common.transforms import world_from_midpoint
        if self.contract["action_frame"] != MIDPOINT_FRAME:
            return None
        if self._world_from_center is None:
            bases = [self.session.arms[s].frame_metadata()["world_from_base"] for s in ("right", "left")]
            self._world_from_center = world_from_midpoint(*bases)
        return self._world_from_center

    def _fields(self) -> dict[str, np.ndarray]:
        from dexjoco2.data.samples import observation_fields

        return observation_fields(self.native_task.observe(), self.session)

    def _observation(self):
        fields = self._fields()
        if getattr(self, "seed_trace", None) is not None:
            self.seed_trace.observation(fields)
        images, _ = self.rendering.capture(self.runtime, self.cameras)
        if self.recording:
            from dexjoco2.data.samples import freeze_sample
            fields.pop("haptic_force_candidate", None)
            fields.update(timestamp=np.float64(self.session.tick / self.session.physics_hz),
                          sim_time=np.float64(self.runtime.world.current_time))
            self.recorded_sample = freeze_sample(fields, images)
        masked = self.contract.get("masked_cameras", ())
        if getattr(self, "leaderboard", False):
            extra = self.tactile_window.boundary(self.session.tick, self.runtime.world.current_time, fields)
        else:
            extra = tactile_observation(fields, self.contract["sides"], self.tactile_modalities, self.tactile_encoding)
        self._last_images = {
            c: np.zeros_like(images[c]) if c in masked else images[c].copy()
            for c in self.contract["cameras"]
        }
        return {
            **extra,
            "agent_pos": encode_state(fields["wrist_pose"], fields["robot_joint_position"], self.contract, self._policy_frame()),
            "pixels": self._last_images,
        }

    def _convert_action(self, action):
        from dexjoco2.control.actions import validate_action

        if action is None and getattr(self, "leaderboard", False):
            # The measured pose can differ from the controller's targets at reset.
            return validate_action(self._held_action.reshape(58))

        from tools.training.common.policy_contract import decode_policy_action

        values = np.asarray(action, dtype=np.float64)
        if values.shape != (self.contract["dim"],) or not np.isfinite(values).all():
            raise ValueError("Expected finite, denormalized physical action matching selected sides")
        full = self._held_action.copy()
        # An unsupervised wrist need not be a valid rotation. Decode only commanded sides.
        active = [self.contract["sides"].index(side) for side in self.active_sides]
        rows = decode_policy_action(values.reshape(-1, 31)[active],
                                    dict(self.contract, sides=self.active_sides), self._policy_frame())
        for side, row in zip(self.active_sides, rows, strict=True):
            full[("right", "left").index(side)] = row
        return validate_action(full.reshape(58))

    def _info(self) -> dict[str, Any]:
        result = dict(self.native_task.info())
        result["is_success"] = bool(self.native_task.state.succeed)
        result["executed_physics_steps"] = self.last_executed_steps
        if self._reset_seed_used is not None:
            result["reset_seed"] = self._reset_seed_used
        return result

    def step(self, action: np.ndarray):
        if self._closed or not self._ready or self._finished:
            raise RuntimeError("Reset the environment before stepping")
        if not _APP.is_running():
            raise SimulatorFault("Isaac Sim has closed")
        full_action = self._convert_action(action)
        if getattr(self, "seed_trace", None) is not None:
            self.seed_trace.write("physics_request", world_action=full_action,
                                  physics_tick=self.session.tick, sim_time=self.runtime.world.current_time)
        was_success = bool(self.native_task.state.succeed)
        if getattr(self, "leaderboard", False):
            def finished():
                state = self.native_task.state
                if self.sensors:
                    self.tactile_window.substep(self.session.tick, self.native_task.tactile)
                return state.done or state.succeed

            count = self.session.step(self.native_task, full_action, stop_condition=finished)
        else:
            count = self.session.step(self.native_task, full_action)
        self._row += 1
        self.last_executed_steps = count
        horizon = self._row >= self._max_episode_steps
        state = self.native_task.state
        terminated = bool(state.done and not state.truncated)
        if getattr(self, "leaderboard", False):
            if getattr(state, "physics_error", False):
                raise SimulatorFault("Invalid task physics")
            terminated |= bool(state.succeed)
        truncated = bool(state.truncated or (horizon and not terminated))
        self._finished = terminated or truncated
        reward = float(self.native_task.state.succeed and not was_success)
        info = self._info()
        info["task_terminated"] = bool(state.done and not state.truncated)
        info["runner_step_limit_reached"] = bool(horizon and not state.done)
        return self._observation(), reward, terminated, truncated, info

    def render(self) -> np.ndarray:
        if self._last_images is None:
            raise RuntimeError("Reset before rendering")
        return self._last_images["ego"].copy()

    def close(self) -> None:
        global _SCENE_ACTIVE
        if self._closed:
            return
        self._closed = True
        try:
            for resource in (self.cameras, self.rendering, self.native_task):
                if resource is not None:
                    resource.close()
            if self.runtime is not None:
                self.runtime.close()
                self.runtime.world.stop()
                self.runtime.world.clear_instance()
        finally:
            _SCENE_ACTIVE = False
