"""Lossless, full-range TacMap video streams in a LeRobot v3 dataset."""
import hashlib
import os
import tempfile
from pathlib import Path

import av
import numpy as np
from av.video.reformatter import ColorRange

from .policy_contract import TACTILE_SHAPE, tactile_video_key

FULL = ColorRange.JPEG.value
GOP = 4
PRESET = "veryfast"


def luma(frame):
    """Y only. FFmpeg may spell full-range 4:2:0 as yuvj420p on decode."""
    if (frame.format.name not in ("yuv420p", "yuvj420p") or frame.color_range != FULL
            or (frame.height, frame.width) != TACTILE_SHAPE):
        raise ValueError("Expected full-range 240x240 8-bit tactile video")
    plane = frame.planes[0]
    return np.frombuffer(plane, np.uint8).reshape(frame.height, plane.line_size)[:, :frame.width].copy()


class GrayWriter:
    def __init__(self, path, fps):
        self.path = path
        self.digest = hashlib.sha256()
        self.container = av.open(str(path), "w")
        stream = self.stream = self.container.add_stream("libx264", rate=fps)
        stream.height, stream.width = TACTILE_SHAPE
        stream.pix_fmt = "yuv420p"
        stream.codec_context.color_range = FULL
        stream.gop_size = GOP
        stream.thread_count = 1
        stream.options = {"qp": "0", "preset": PRESET}

    def write(self, gray):
        if gray.dtype != np.uint8 or gray.shape != TACTILE_SHAPE:
            raise ValueError("Expected uint8 TacMap gray levels")
        self.digest.update(np.ascontiguousarray(gray))
        frame = av.VideoFrame(self.stream.width, self.stream.height, "yuv420p")
        frame.color_range = FULL
        y, u, v = frame.planes
        np.frombuffer(y, np.uint8).reshape(frame.height, y.line_size)[:, :frame.width] = gray
        for plane in (u, v):
            np.frombuffer(plane, np.uint8).fill(128)
        self.container.mux(self.stream.encode(frame))

    def finish(self):
        self.container.mux(self.stream.encode())
        self.container.close()


class MixedEncoder:
    """Delegate RGB to LeRobot. Return one temporary file per tactile key for its shard writer."""

    def __init__(self, rgb, fps, keys):
        self.rgb, self.fps = rgb, fps
        self.keys = tuple(keys)
        self.gray = {}
        self.hashes = {}

    def start_episode(self, video_keys, temp_dir, depth_video_keys):
        self.rgb.start_episode([k for k in video_keys if k not in self.keys], temp_dir, depth_video_keys)
        for key in self.keys:
            # LeRobot removes the parent directory after consuming each file.
            self.gray[key] = GrayWriter(Path(tempfile.mkdtemp(dir=temp_dir)) / "tactile.mp4", self.fps)

    def feed_frame(self, video_key, image):
        if video_key in self.gray:
            self.gray[video_key].write(image[..., 0])
        else:
            self.rgb.feed_frame(video_key, image)

    def finish_episode(self):
        result = self.rgb.finish_episode()
        for key, writer in self.gray.items():
            writer.finish()
            result[key] = writer.path, None
        self.hashes = {k: w.digest.hexdigest() for k, w in self.gray.items()}
        self.gray.clear()
        return result

    def cancel_episode(self):
        for writer in self.gray.values():
            writer.container.close()
        self.gray.clear()
        self.rgb.cancel_episode()

    def close(self):
        self.cancel_episode()
        self.rgb.close()


def update_encoding_info(meta, keys):
    """Correct the generic RGB settings written for every video by LeRobot 0.7.1."""
    from lerobot.datasets.io_utils import write_info

    for key in keys:
        info = meta.features[key]["info"]
        info.update({"video.g": GOP, "video.crf": None, "video.preset": PRESET,
                     "video.extra_options": {"qp": "0", "color_range": "pc"},
                     "video.color_range": "pc", "video.pix_fmt": "yuv420p"})
    write_info(meta.info, meta.root)


def validate_shards(meta, records, keys):
    """Verify every decoded byte and timestamp after final MP4 concatenation."""
    for key in keys:
        groups = {}
        for row in records:
            i = row["episode_index"]
            path = meta.root / meta.get_video_file_path(i, key)
            groups.setdefault(path, []).append(row)
        for path, rows in groups.items():
            with av.open(str(path)) as video:
                stream = video.streams.video[0]
                if stream.codec_context.name != "h264":
                    raise ValueError(f"Expected H.264 in {path}")
                stream.thread_count = 1
                frames = video.decode(stream)
                offset = 0
                for row in rows:
                    ep = meta.episodes[row["episode_index"]]
                    for field, position in (("from_timestamp", offset), ("to_timestamp", offset + row["frames"])):
                        if abs(ep[f"videos/{key}/{field}"] - position / meta.fps) > 1e-4:
                            raise ValueError(f"Incorrect episode offset for {path}")
                    digest = hashlib.sha256()
                    for _ in range(row["frames"]):
                        frame = next(frames, None)
                        if (frame is None or frame.pts is None
                                or abs(float(frame.pts * frame.time_base) - offset / meta.fps) > 1e-4):
                            raise ValueError(f"Missing or mistimed tactile frame {path}:{offset}")
                        digest.update(luma(frame))
                        offset += 1
                    if digest.hexdigest() != row["gray_sha256"][key]:
                        raise ValueError(f"Tactile gray values changed in {path} at episode {row['episode_index']}")
                if next(frames, None) is not None:
                    raise ValueError(f"Extra tactile frames in {path}")


class VideoHandFrames:
    """Read one hand by absolute row, using the episode's own per-key shard offsets."""

    def __init__(self, meta, side, selected):
        from .policy_contract import tactile_keys
        self.keys = tactile_keys([side])
        self.fps = meta.fps
        self.segments = {}
        for i in selected:
            ep = meta.episodes[i]
            start, stop = ep["dataset_from_index"], ep["dataset_to_index"]
            segment = []
            for sensor in self.keys:
                key = tactile_video_key(sensor)
                path = meta.root / meta.get_video_file_path(i, key)
                if not path.is_file():
                    raise FileNotFoundError(path)
                first = ep[f"videos/{key}/from_timestamp"] * self.fps
                end = ep[f"videos/{key}/to_timestamp"] * self.fps
                if (first < 0 or abs(first - round(first)) > .01
                        or abs(end - round(first) - (stop - start)) > .01):
                    raise ValueError(f"Bad tactile offsets for episode {i}, {key}")
                segment.append((path, round(first) - start))
            self.segments[start] = (stop, segment)
        self.starts = np.asarray(sorted(self.segments))
        self._opened = {}
        self._pid = None

    def __getstate__(self):
        return dict(self.__dict__, _opened={}, _pid=None)

    def _decode(self, path, index):
        # No shared FFmpeg seek cursors after a dataloader fork.
        if self._pid != os.getpid():
            for video in self._opened.values():
                video.close()
            self._opened = {}
            self._pid = os.getpid()
        video = self._opened.pop(path, None)
        if video is None:
            if len(self._opened) >= 20:
                self._opened.pop(next(iter(self._opened))).close()
            video = av.open(str(path))
            video.streams.video[0].thread_count = 1
        self._opened[path] = video
        stream = video.streams.video[0]
        target = round(index / self.fps / stream.time_base)
        video.seek(target, stream=stream)
        for frame in video.decode(stream):
            if frame.pts == target:
                return luma(frame)
            if frame.pts is None or frame.pts > target:
                break
        raise ValueError(f"Missing tactile timestamp {index}/{self.fps} in {path}")

    def read(self, index):
        pos = self.starts.searchsorted(index, side="right") - 1
        if pos < 0:
            raise IndexError(index)
        stop, segment = self.segments[self.starts[pos]]
        if index >= stop:
            raise IndexError(index)
        return np.stack([self._decode(path, index + offset) for path, offset in segment]).astype(np.float32)
