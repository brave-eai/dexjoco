"""Read a current-format episode without Isaac; optionally check its RGB videos.

Run from the repository root with the collection dependencies installed.
This example is read-only and does not judge whether an episode is suitable for training.
"""
import argparse
import json
from pathlib import Path

from dexjoco2.data.episode_reader import ReplayEpisode, episode_paths
from dexjoco2.data.layout import field_path
from dexjoco2.data.metadata import read_metadata
from dexjoco2.tasks import load_task_config


def inspect(path, *, row=0, check_videos=False):
    paths = episode_paths(path)
    if len(paths) != 1:
        raise ValueError('Select one episode directory or its episode.zarr')
    path = paths[0]
    metadata = read_metadata(path)
    task = metadata['task_name']
    config = load_task_config(task)
    episode = ReplayEpisode(path, task, task_fields=config.DATA_FIELDS,
                            comparison_fields=tuple(config.REPLAY_TOLERANCES))
    if not 0 <= row < episode.frames:
        raise ValueError(f'--row must be between 0 and {episode.frames - 1}')
    fields = {name: dict(path=field_path(name, schema=episode.schema),
                         shape=list(array.shape), dtype=array.dtype.name,
                         units=episode.schema[name].units)
              for name, array in sorted(episode.data.items())}
    videos = {}
    for camera in metadata.get('image_shapes', {}):
        video = path.parent / 'videos' / f'{camera}.mp4'
        info = dict(path=str(video), exists=video.is_file())
        if check_videos:
            if not video.is_file():
                raise ValueError(f'Missing recorded RGB video: {video}')
            import imageio_ffmpeg
            frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(video))
            if frames != episode.frames:
                raise ValueError(f'{camera}: {frames} RGB frames, expected {episode.frames}')
            info.update(frames=frames, duration_s=seconds)
        videos[camera] = info
    # episode.data uses field names; Zarr itself uses the paths shown in fields.
    return dict(
        path=str(path.parent), task=task, episode_id=metadata['episode_id'],
        source_episode_id=metadata['source_episode_id'], root_episode_id=metadata['root_episode_id'],
        operation_mode=metadata['operation_mode'], active_sides=list(episode.active_sides),
        frames=episode.frames, data_fps=episode.fps, physics_hz=episode.physics_hz,
        duration_s=float(episode.durations.sum()), success=episode.success,
        end_reason=metadata['end_reason'], success_location=episode.success_location,
        replay_mode=metadata.get('replay_mode'), debug_enabled=metadata.get('debug_enabled', False),
        initialization_steps=len(episode.initialization['request_action']),
        fields=fields,
        depths={name: dict(shape=list(array.shape), dtype=array.dtype.name)
                for name, array in episode.depths.items()},
        final_fields={name: dict(shape=list(array.shape), dtype=array.dtype.name)
                      for name, array in episode.final.items()},
        sample=dict(row=row, timestamp=float(episode.timestamps[row]),
                    duration_s=float(episode.durations[row]),
                    action=episode.action[row].tolist(),
                    wrist_pose=episode.wrist_pose(row).tolist()),
        videos=videos, video_frame_counts_checked=check_videos,
        diagnostic_warnings=episode.diagnostic_warnings,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='One episode directory or episode.zarr')
    parser.add_argument('--row', type=int, default=0, help='Pre-action observation and action to display')
    parser.add_argument('--check-videos', action='store_true', help='Decode and count recorded RGB frames')
    args = parser.parse_args()
    try:
        result = inspect(args.input, row=args.row, check_videos=args.check_videos)
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
