"""Small recordings for offline tests. All writes go to a pytest temporary directory."""
import numpy as np

from dexjoco2.control.actions import SIDES
from dexjoco2.data.episode_reader import ReplayEpisode
from dexjoco2.data.episode_writer import EpisodeWriter
from dexjoco2.data.initialization import pack_prelude
from dexjoco2.data.samples import terminal_sample
from dexjoco2.data.schema import training_metadata
from dexjoco2.tasks import TASK_MAPPING, load_task_config


def task_fields(task):
    config = load_task_config(task)
    return dict(task_fields=config.DATA_FIELDS, comparison_fields=tuple(config.REPLAY_TOLERANCES))


def read_episode(directory, task='insert_usb'):
    return ReplayEpisode(directory / 'episode.zarr', task, **task_fields(task))


def action(row):
    target = np.zeros(58)
    target[[3, 32]] = 1.
    target[0] = .01 * (row + 1)
    target[7:29] = np.arange(22) * .01
    return target


def observation(tick, task='insert_usb'):
    fields = {
        name: np.zeros(spec.shape, dtype=spec.dtype)
        for name, spec in load_task_config(task).DATA_FIELDS.items() if spec.required
    }
    pose = np.array([tick * .001, 0, 0, 1, 0, 0, 0], np.float32)
    fields.update(
        timestamp=np.float64(tick / 120), sim_time=np.float64((tick + 1) / 120),
        wrist_pose=np.tile(pose, (2, 1)), object_pose=pose[None],
        robot_joint_position=np.full((2, 29), tick * .01, np.float32),
        robot_joint_velocity=np.zeros((2, 29), np.float32),
    )
    return fields


def start_writer(directory, task='insert_usb', **options):
    spec = TASK_MAPPING[task]
    frames = {side: dict(world_from_base=np.eye(4), link7_to_canonical_wrist=np.eye(4))
              for side in SIDES}
    metadata = dict(
        training_metadata(), task_name=task, operation_mode=spec.mode,
        physics_hz=120, post_success_seconds=0., success_sim_time=12 / 120,
        robot_frames=dict(sides=frames), object_pose_paths=['/World/Object'],
        initial_object_poses={'object_pose': [0., 0, 0, 1, 0, 0, 0]},
        reset_recipe={'object_poses': {}}, camera_paths={}, tactile=None,
    )
    metadata.update(options)
    prelude = pack_prelude([dict(
        request_action=action(0), request_arm_update=[side in spec.active_sides for side in SIDES],
        request_hand_blend=[1., 1.], request_sim_time=0.,
    )])
    writer = EpisodeWriter(directory, metadata, blocking=True, **task_fields(task))
    writer.set_initialization(prelude)
    return writer


def write_episode(directory, task='insert_usb', **options):
    """One preparation tick, three actions (4, 4, 3 ticks), then a separate final state."""
    writer = start_writer(directory, task, **options)
    try:
        for row, tick in enumerate((0, 4, 8)):
            assert writer.submit(dict(observation(tick, task), action=action(row)), {}), writer.error
        writer.finish(True, final_observation=terminal_sample(observation(11, task), writer.schema))
    finally:
        writer.close()
    assert writer.saved, writer.error
    return writer.path
