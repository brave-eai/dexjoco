"""Read one aligned step from the downloaded DexJoCo2 packages without Isaac."""
import argparse
from pathlib import Path

import pyarrow.parquet as pq
import zarr


def read_step(root, task, episode_id=None, step=0):
    filters = [('task', '=', task)]
    if episode_id:
        filters.append(('episode_id', '=', episode_id))
    rows = pq.read_table(root / 'metadata/episodes.parquet', filters=filters)
    if not rows.num_rows:
        raise ValueError('No matching task and episode in the dataset index')
    row = rows.slice(0, 1).to_pylist()[0]
    if not 0 <= step < row['frames']:
        raise ValueError(f"Select a step between 0 and {row['frames'] - 1}")

    # The index describes the full release. Open only the installed packages.
    episode = Path(row['task']) / row['episode_id']
    samples = {}
    core = root / 'core' / episode
    if core.is_dir():
        data = zarr.open_group(str(core / 'episode.zarr'), mode='r')['data']
        samples['action'] = data['action'][step]
        samples['wrist_pose'] = data['observation/wrist_pose'][step]
        contacts = zarr.open_group(str(core / 'contacts.zarr'), mode='r')
        samples['finger_wrench'] = contacts['finger_wrench'][step]

    tactile = root / 'tactile' / episode
    if tactile.is_dir():
        maps = zarr.open_array(str(tactile / 'maps.zarr'), mode='r')
        samples['tactile'] = maps[step]

    teleop = root / 'teleop' / episode
    if teleop.is_dir():
        inputs = zarr.open_group(str(teleop / 'inputs.zarr'), mode='r')
        for name in ('glove_node_pose', 'glove_node_pose_valid', 'vive_pose'):
            samples[name] = inputs[name][step]

    # Video frame i corresponds to the pre-action observation at step i.
    videos = {}
    for package in ('rgb_standard', 'rgb_randomized'):
        folder = root / package / episode / 'videos'
        if folder.is_dir():
            videos[package] = sorted(folder.glob('*.mp4'))
    if not samples and not videos:
        raise ValueError(f'No packages installed for {episode}')
    return row, samples, videos


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/dexjoco2'))
    parser.add_argument('--task', required=True)
    parser.add_argument('--episode-id', help='Demo UUID, defaulting to the first entry for this task')
    parser.add_argument('--step', type=int, default=0)
    args = parser.parse_args()
    try:
        row, samples, videos = read_step(args.root, args.task, args.episode_id, args.step)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print(f"{row['task']} / {row['episode_id']} / {row['frames']} steps at {row['data_fps']} Hz")
    for name, value in samples.items():
        print(f'{name}[{args.step}] {value.shape} {value.dtype}')
    for package, paths in videos.items():
        for path in paths:
            print(f'{package} frame {args.step} in {path}')


if __name__ == '__main__':
    main()
