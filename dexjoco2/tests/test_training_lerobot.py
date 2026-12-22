"""Exercise ACT-Deform, the training CLI and checkpoint reload in the separate LeRobot environment."""
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig

import numpy as np
import pytest

pytest.importorskip('lerobot', minversion='0.7.1')

import pyarrow.parquet as pq
import torch
from lerobot.configs import PreTrainedConfig, RGBEncoderConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE

from tools.training import dexjoco2lerobot as converter
from tools.training.common import policy_contract as contract
from tools.training.common.checkpoint import integration, validate_checkpoint_contract
from tools.training.common.dataset import PolicyTrainingDataset
from tools.training.common.lerobot_compat import conversion_writers
from tools.training.multi_task.merge_dataset import merge
from tools.training.policies import register_policies
from tools.training.policies.act_deform.configuration_act_deform import ACTDeformConfig
from tools.training.policies.act_deform.modeling_act_deform import ACTDeformPolicy


@pytest.mark.parametrize('legacy,current,modality', [
    ('act_tac', 'act_deform', 'deform_map'),
    ('act-tac', 'act_deform', 'deform_map'),
    ('act_univtac', 'act_deform', 'deform_map'),
    ('pi05_tactile', 'pi05_wrench', 'finger_wrench'),
])
def test_legacy_policy_checkpoint(tmp_path, legacy, current, modality):
    register_policies()
    control = dict(signature='test', control_mode='bimanual', sides=['right', 'left'])
    config = dict(type=legacy, device='cpu')
    if current == 'pi05_wrench':
        config['tactile_sides'] = control['sides']
    (tmp_path / 'config.json').write_text(json.dumps(config))
    policy = PreTrainedConfig.from_pretrained(tmp_path)
    assert policy.type == current
    assert contract.policy_tactile(policy, control) == (modality,)

    metadata = integration(control, policy, (modality,))
    assert metadata['model'] == current
    metadata['model'] = legacy
    (tmp_path / 'integration.json').write_text(json.dumps(metadata))
    validate_checkpoint_contract(tmp_path, control, policy, (modality,))
    with pytest.raises(ValueError, match='Checkpoint model'):
        validate_checkpoint_contract(tmp_path, control, policy, ())

    policy.save_pretrained(tmp_path / 'new')
    assert json.loads((tmp_path / 'new/config.json').read_text())['type'] == current


def write_dataset(root, instruction):
    """Two episodes with bilateral sensors and paired RGB videos."""
    task = root.name
    sides = ['right', 'left']
    sensors = contract.tactile_features(sides, contract.TACTILE_MODALITIES)
    shapes = {**sensors, 'action': (62,), 'observation.state': (62,)}
    features = {key: dict(dtype='float32', shape=shape, names=None) for key, shape in shapes.items()}
    cameras = [f'observation.images.{prefix}{key}' for prefix in ('', 'randomized_') for key in converter.CAMERAS]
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
                frame.update({key: np.full((64, 64, 3), 30 * value + 90 * ('randomized_' in key), np.uint8)
                              for key in cameras})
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
    assert {p.name for p in merged_dataset.iterdir()} == {'meta', 'sources.json'}
    evaluation = contract.merged_sources(merged_dataset)
    assert evaluation[cabinet.name]['masked_cameras'] == ['wrist_right', 'wrist_left']
    assert 'masked_cameras' not in evaluation[assembly.name]
    data = PolicyTrainingDataset('joint', merged_dataset, rgb_source='full', episodes=[0, 2],
                                 tactile_modalities=contract.TACTILE_MODALITIES)
    assert data.episodes == [0, 2, 4, 6] and len(data) == 12
    assert data.meta.get_data_file_path(2).is_relative_to(assembly)
    assert data.meta.get_video_file_path(4, 'observation.images.ego').is_relative_to(cabinet)
    restricted, normal, randomized = data.__getitems__([1, 4, 7])
    assert normal['task_index'] == 1 and normal['index'] == 7
    np.testing.assert_array_equal(normal['observation.tactile.right.thumb'], np.ones(contract.TACTILE_SHAPE))
    assert restricted['observation.images.ego'].any() and normal['task'] == 'assembly'
    assert randomized['observation.images.ego'].float().mean() > restricted['observation.images.ego'].float().mean()
    for key in ('action', 'observation.tactile.left.thumb', 'observation.finger_wrench.left'):
        torch.testing.assert_close(randomized[key], restricted[key])
    np.testing.assert_array_equal(restricted['observation.finger_wrench.left'], np.ones((5, 6)))
    np.testing.assert_array_equal(restricted['observation.tactile.left.thumb'], np.ones(contract.TACTILE_SHAPE))
    for side in ('right', 'left'):
        key = f'observation.images.wrist_{side}'
        assert not data[1][key].any() and not restricted[key].any() and normal[key].any()
        assert not randomized[key].any()

    root = Path(__file__).resolve().parents[1]
    output = tmp_path / 'train'
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
               OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')

    # Exercise the installed command outside the checkout, then resume via the original module.
    env.pop('PYTHONPATH', None)
    command = Path(sysconfig.get_path('scripts')) / 'dexjoco2-train-multi'
    subprocess.run([
        command, f'--config_path={root / "tools/training/multi_task/configs/act.json"}',
        f'--dataset.root={merged_dataset}', f'--output_dir={output}', '--trackio.enable=false',
        '--policy.device=cpu', '--policy.pretrained_backbone_weights=null', '--policy.dim_model=32',
        '--policy.n_heads=4', '--policy.dim_feedforward=64', '--policy.n_encoder_layers=1',
        '--policy.use_vae=false', '--policy.chunk_size=2', '--policy.n_action_steps=2',
        '--dataset.video_backend=pyav', '--num_workers=0', '--batch_size=2', '--steps=1',
        '--save_freq=1', '--dataset.eval_split=0.5', '--eval_steps=1', '--rgb-source=full',
    ], cwd=tmp_path, env=env, check=True, timeout=180)
    first = output / 'checkpoints/000001/pretrained_model'
    subprocess.run([sys.executable, '-m', 'tools.training.multi_task.train',
                    f'--config_path={first / "train_config.json"}', '--resume=true', '--steps=2'],
                   cwd=root, env=env, check=True, timeout=180)
    resumed = output / 'checkpoints/000002'
    assert (resumed / 'training_state/task_sampling.txt').read_text().strip() == 'balanced'
    assert (resumed / 'training_state/rgb_source.txt').read_text().strip() == 'full'
    assert (resumed / 'pretrained_model/model.safetensors').stat().st_size > 0
    assert (resumed / 'pretrained_model/integration.json').read_bytes() == (first / 'integration.json').read_bytes()
    assembly.rename(tmp_path / 'moved')
    with pytest.raises(FileNotFoundError, match='dexjoco2-merge'):
        contract.merged_sources(merged_dataset)
    (tmp_path / 'moved').rename(assembly)
    (assembly / 'provenance.json').write_text((cabinet / 'provenance.json').read_text())
    with pytest.raises(ValueError, match='Source metadata changed'):
        contract.merged_sources(merged_dataset)


def make_act_deform_policy(keys, **kwargs):
    # An environment state lets us exercise ACT without a camera or downloaded weights.
    config = ACTDeformConfig(
        input_features={
            OBS_STATE: PolicyFeature(FeatureType.STATE, (62,)),
            OBS_ENV_STATE: PolicyFeature(FeatureType.ENV, (2,)),
        },
        output_features={ACTION: PolicyFeature(FeatureType.ACTION, (62,))},
        device='cpu', use_vae=False, n_encoder_layers=1, dim_feedforward=64,
        chunk_size=2, n_action_steps=2, tactile_keys=keys,
        tactile_shape=(64, 64), tactile_image_size=(64, 64), **kwargs,
    )
    return ACTDeformPolicy(config)


@pytest.mark.parametrize('mode,dim', [('feat', 512), ('full', 32)])
def test_hand_and_finger_identity(mode, dim):
    # Only the sensor receiving contact changes between the three batch elements.
    keys = ['observation.tactile.left.index', 'observation.tactile.right.index', 'observation.tactile.right.thumb']
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        policy = make_act_deform_policy(keys, tactile_type=mode, dim_model=dim, use_finger_embedding=True)
    batch = {OBS_STATE: torch.zeros(3, 62), OBS_ENV_STATE: torch.zeros(3, 2)}
    for i, key in enumerate(keys):
        batch[key] = torch.zeros(3, 64, 64)
        batch[key][i] = 15

    actions = policy.predict_action_chunk(batch)
    assert not torch.allclose(actions[0], actions[1])  # Same finger, different hand.
    assert not torch.allclose(actions[1], actions[2])  # Same hand, different finger.
    policy.config.tactile_keys = keys[::-1]
    torch.testing.assert_close(policy.predict_action_chunk(batch), actions, atol=1e-5, rtol=1e-5)

    policy.train()
    batch[ACTION] = torch.zeros_like(actions)
    batch['action_is_pad'] = torch.zeros(3, 2, dtype=torch.bool)
    loss, _ = policy(batch)
    loss.backward()
    for embedding in (policy.model.hand_embedding, policy.model.finger_embedding):
        grad = embedding.weight.grad
        assert torch.isfinite(grad).all() and grad[:2].abs().sum(dim=1).gt(0).all()
    assert not policy.model.finger_embedding.weight.grad[2:].any()


def test_legacy_config_preserves_sensor_symmetry():
    keys = ['observation.tactile.right.thumb', 'observation.tactile.right.index']
    policy = make_act_deform_policy(keys)
    assert not hasattr(policy.model, 'hand_embedding')
    assert not hasattr(policy.model, 'finger_embedding')
    depth = torch.zeros(2, 64, 64)
    depth[0] = 15
    batch = {OBS_STATE: torch.zeros(2, 62), OBS_ENV_STATE: torch.zeros(2, 2),
             keys[0]: depth, keys[1]: depth.flip(0)}
    actions = policy.predict_action_chunk(batch)
    torch.testing.assert_close(actions[0], actions[1], atol=1e-5, rtol=1e-5)
