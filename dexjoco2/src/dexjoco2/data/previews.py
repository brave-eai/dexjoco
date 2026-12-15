"""Optional display videos, streamed from stored arrays before episode publication."""
from pathlib import Path

import numpy as np

from .video import rgb_encoder


def add_preview_arguments(parser):
    parser.add_argument('--tactile-preview', action='store_true',
                        help='Export a tactile preview MP4; raw tactile arrays are saved independently.')
    parser.add_argument('--depth-preview', action='store_true',
                        help='Export depth preview MP4s; requires --save-depth.')


def _video(path, frames, size, fps, crf, preset):
    with rgb_encoder(path, size, fps, crf, preset) as write:
        for frame in frames:
            write(np.ascontiguousarray(frame))


def tactile_video(directory, pads, fps, crf, preset):
    from dexjoco2.sensors.sharpa_tactile import tactile_rgb, tactile_image_metadata
    def frames():
        for row in range(len(pads)):
            rgb = tactile_rgb(pads[row])
            yield np.concatenate([np.concatenate(list(hand), axis=1) for hand in rgb], axis=0)
    height, width = pads.shape[-2:]
    _video(Path(directory) / 'videos/tactile.mp4', frames(), (width * 5, height * 2), fps, crf, preset)
    return dict(path='videos/tactile.mp4', **tactile_image_metadata(),
                rows=['right', 'left'], columns=['thumb', 'index', 'middle', 'ring', 'pinky'])


def depth_video(directory, name, depth, bounds, fps, crf, preset):
    lo, hi = bounds
    if not np.isfinite([lo, hi]).all():
        lo, hi = 0., 1.
    if hi <= lo:
        hi = lo + 1e-6
    def frames():
        for row in range(len(depth)):
            frame = depth[row]
            valid = np.isfinite(frame) & (frame > 0)
            gray = np.zeros(frame.shape, dtype=np.uint8)
            # Reserve black for invalid pixels; valid depth spans 1..255.
            gray[valid] = 1 + (np.clip((frame[valid] - lo) / (hi - lo), 0, 1) * 254).astype(np.uint8)
            yield np.repeat(gray[..., None], 3, axis=2)
    height, width = depth.shape[1:]
    path = f'videos/{name}_depth.mp4'
    _video(Path(directory) / path, frames(), (width, height), fps, crf, preset)
    return dict(path=path, min_m=lo, max_m=hi, invalid_pixel_value=0)
