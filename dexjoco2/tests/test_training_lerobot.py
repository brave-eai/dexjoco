"""Exercise the training CLI and checkpoint reload in the separate LeRobot environment."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip('lerobot', minversion='0.7.1')

import pyarrow.parquet as pq
from lerobot.configs import RGBEncoderConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from tools.training import dexjoco2lerobot as converter
from tools.training.common import policy_contract as contract
from tools.training.common.dataset import PolicyTrainingDataset
from tools.training.common.lerobot_compat import conversion_writers
from tools.training.multi_task.merge_dataset import merge


def write_dataset(root, instruction):
    """Two episodes with different joint values, bilateral sensors and three real videos."""
    task = root.name
    sides = ['right', 'left']
    sensors = contract.tactile_features(sides, contract.TACTILE_MODALITIES)
    shapes = {**sensors, 'action': (62,), 'observation.state': (62,)}
    features = {key: dict(dtype='float32', shape=shape, names=None) for key, shape in shapes.items()}
    cameras = [f'observation.images.{key}' for key in converter.CAMERAS]
    for key in cameras:
        features[key] = dict(dtype='video', shape=(3, 64, 64), names=['channels', 'height', 'width'])
    dataset = LeRobotDataset.create(
        repo_id=task, root=root, fps=30, features=features, robot_type='panda_sharpa',
        video_backend='pyav', streaming_encoding=True, encoder_threads=1,
        rgb_encoder=RGBEncoderConfig(vcodec='h264', crf=25),
    )
    with conversion_writers('zstd', converter.tactile_arrow_from_dict, converter.episode_stats):
        for episode in range(2):
            for row in range(3):
                value = episode * 3 + row
                frame = {key: np.full(shape, value, np.float32) for key, shape in sensors.items()}
                frame.update({key: np.full((64, 64, 3), 30 * value, np.uint8) for key in cameras})
                frame['action'] = frame['observation.state'] = np.arange(62, dtype=np.float32) + value
                dataset.add_frame(dict(frame, task=instruction))
            dataset.save_episode()
        dataset.finalize()
    assert not any(k.startswith('observation.tactile.') for k in dataset.meta.stats)
    columns = pq.ParquetFile(next((root / 'meta/episodes').rglob('*.parquet'))).schema_arrow.names
    assert not any(k.startswith('stats/observation.tactile.') for k in columns)
    report = dict(task=task, instruction=instruction, active_sides=sides, action='rotation6d (matrix columns)',
                  tactile_units='mm', finger_order=contract.FINGERS, finger_wrench=contract.WRENCH_CONVENTION,
                  episodes=[dict(episode_index=i, source=str(root / str(i))) for i in range(2)])
    (root / 'provenance.json').write_text(json.dumps(report))


def test_cpu_act_training_and_resume(tmp_path):
    """Use a fresh process per run to exercise native CLI parsing and checkpoint reload."""
    cabinet, assembly = tmp_path / 'cabinet_retrieval', tmp_path / 'assembly'
    write_dataset(cabinet, 'Retrieve by touch')
    write_dataset(assembly, 'assembly')
    single = PolicyTrainingDataset(cabinet.name, cabinet)
    assert single.meta.camera_keys == ['observation.images.ego']
    merged_dataset = tmp_path / 'joint'
    merge([cabinet, assembly], merged_dataset)
    evaluation = contract.merged_sources(merged_dataset)
    assert evaluation[cabinet.name]['masked_cameras'] == ['wrist_right', 'wrist_left']
    assert 'masked_cameras' not in evaluation[assembly.name]
    data = PolicyTrainingDataset('joint', merged_dataset, tactile_modalities=contract.TACTILE_MODALITIES)
    restricted, normal = data.__getitems__([1, 7])
    assert restricted['observation.images.ego'].any() and normal['task'] == 'assembly'
    np.testing.assert_array_equal(restricted['observation.finger_wrench.left'], np.ones((5, 6)))
    np.testing.assert_array_equal(restricted['observation.tactile.left.thumb'], np.ones(contract.TACTILE_SHAPE))
    for side in ('right', 'left'):
        key = f'observation.images.wrist_{side}'
        assert not data[1][key].any() and not restricted[key].any() and normal[key].any()

    root = Path(__file__).resolve().parents[1]
    output = tmp_path / 'train'
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
               OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')

    def train(*args):
        subprocess.run([sys.executable, '-m', 'tools.training.multi_task.train', *args],
                       cwd=root, env=env, check=True, timeout=180)

    train('--config_path=tools/training/multi_task/configs/act.json',
          f'--dataset.root={merged_dataset}', f'--output_dir={output}', '--trackio.enable=false',
          '--policy.device=cpu', '--policy.pretrained_backbone_weights=null', '--policy.dim_model=32',
          '--policy.n_heads=4', '--policy.dim_feedforward=64', '--policy.n_encoder_layers=1',
          '--policy.use_vae=false', '--policy.chunk_size=2', '--policy.n_action_steps=2',
          '--dataset.video_backend=pyav', '--num_workers=0', '--batch_size=2', '--steps=1',
          '--save_freq=1', '--dataset.eval_split=0.5', '--eval_steps=1')
    first = output / 'checkpoints/000001/pretrained_model'
    train(f'--config_path={first / "train_config.json"}', '--resume=true', '--steps=2')
    resumed = output / 'checkpoints/000002'
    assert (resumed / 'training_state/task_sampling.txt').read_text().strip() == 'balanced'
    assert (resumed / 'pretrained_model/model.safetensors').stat().st_size > 0
    assert (resumed / 'pretrained_model/integration.json').read_bytes() == (first / 'integration.json').read_bytes()
