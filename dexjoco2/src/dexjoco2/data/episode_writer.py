"""Bounded streaming Zarr-v2 / H.264 writer with atomic publication.

One worker owns all files and encoders. A hidden partial directory is renamed
atomically only after all arrays and videos have closed successfully. No frame
duplication, timestamp synthesis, or unbounded episode buffer is used.
"""
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
import queue
import shutil
import threading
import time

import numpy as np

from dexjoco2.randomization.recipes import validate_reset_recipe
from .outcome import new_identity, outcome_flags
from .schema import episode_schema, validate_fields, validate_final_fields, action_timing, validate_semantic_metadata
from dexjoco2_common.timing import validate_sensor_timing, validate_simulation_times
from .quality import EpisodeQuality
from .layout import field_path, feature_metadata
from .metadata import METADATA_REFERENCE, write_metadata, metadata_snapshot
from .previews import tactile_video, depth_video
from .initialization import validate_prelude, write_initialization
from .integrity import validate_storage
from .video import rgb_encoder, validate_videos


class EpisodeWriter:
    def __init__(self, output_dir, metadata, fps=30, queue_size=8, *, task_fields, comparison_fields,
                 crf=18, preset='veryfast', blocking=False,
                 field_batch_size=8, tactile_preview=False, depth_preview=False):
        import imageio_ffmpeg
        import zarr
        import numcodecs  # noqa: F401
        if int(zarr.__version__.split('.')[0]) != 2:
            raise RuntimeError('Collection requires zarr>=2.18,<3')
        if not np.isfinite(fps) or fps <= 0 or queue_size < 1:
            raise ValueError('fps and queue_size must be positive')
        if isinstance(field_batch_size, bool) or not isinstance(field_batch_size, int) or not 1 <= field_batch_size <= 64:
            raise ValueError('field_batch_size must be an integer in [1, 64]')
        if depth_preview and not metadata.get('save_depth'):
            raise ValueError('Depth preview requires depth capture')
        self.tactile_preview, self.depth_preview = bool(tactile_preview), bool(depth_preview)
        self.field_batch_size = field_batch_size
        imageio_ffmpeg.get_ffmpeg_exe()
        self.metadata = metadata_snapshot(dict(metadata, **new_identity(metadata)))
        self._initial_metadata = metadata_snapshot(self.metadata)
        validate_semantic_metadata(self.metadata)
        if {'done', 'truncated'} & self.metadata.keys():
            raise ValueError('done/truncated are derived from frames and end_reason')
        self.schema = episode_schema(self.metadata, task_fields=task_fields, comparison_fields=comparison_fields)
        task_name = self.metadata.get('task_name')
        if not isinstance(task_name, str) or not task_name.isidentifier():
            raise ValueError('Episode task_name must be a task identifier')
        self.fps = float(fps)
        if not 0 <= crf <= 51 or preset not in ('veryfast', 'fast', 'medium', 'slow', 'slower'):
            raise ValueError('Invalid H.264 quality settings')
        self.crf, self.preset, self.blocking = int(crf), preset, blocking
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        kind = 'replay' if self.metadata.get('replay') else 'demo'
        name = f'{task_name}_{kind}_{datetime.now():%Y-%m-%d_%H-%M-%S_%f}'
        self.path = self.output_dir / name
        self.partial = self.output_dir / ('.' + name + '.partial')
        self.partial.mkdir()
        self.frames = 0
        self.submitted = 0
        self.dropped = 0
        self.error = ''
        self.saved = False
        self.timings = dict(zarr_fields=0., rgb_encoder_feed=0., depth_store=0., rgb_encoder_flush=0., tactile_preview=0., depth_preview=0.)
        self._initialization = None
        self._final_observation = None
        self._end_reason = None
        self._success = False
        self._keep_failed = False
        self._stop = threading.Event()
        self._publication_lock = threading.Lock()
        self._queue = queue.Queue(maxsize=queue_size)
        self._thread = threading.Thread(target=self._write, name='episode-writer', daemon=True)
        self._thread.start()

    @property
    def done(self):
        return not self._thread.is_alive()

    @property
    def success_requested(self):
        return self._success and not self.error

    def set_initialization(self, arrays):
        """Own a snapshot before the first submission; only the worker writes files."""
        if self.submitted or self._stop.is_set() or self._initialization is not None:
            raise RuntimeError("Initialization must be set once, before the first submission")
        snapshot = {name: np.array(value, copy=True) for name, value in arrays.items()}
        validate_prelude(snapshot, active_sides=validate_semantic_metadata(self.metadata))
        self._initialization = snapshot

    def submit(self, fields, images, depths=None):
        """Transfer immutable arrays; online aborts overflow, offline waits."""
        if self._stop.is_set() or self.error:
            return False
        try:
            frame = (fields, images, depths or {})
            if self.blocking:
                # Offline rendering can wait for the encoder without losing a
                # frame. Poll errors so a failed worker cannot deadlock us.
                while True:
                    if self.error or self._stop.is_set() or self.done:
                        return False
                    try:
                        self._queue.put(frame, timeout=.1)
                        break
                    except queue.Full:
                        continue
            else:
                self._queue.put_nowait(frame)
            self.submitted += 1
            return True
        except queue.Full:
            self.dropped += 1
            self.error = (f'Writer queue full (processed={self.frames}, submitted={self.submitted}); '
                          'episode discarded (no silent frame loss)')
            self.finish(False)
            return False

    def fail(self, reason):
        """Stop an unpublishable episode while retaining its partial files."""
        with self._publication_lock:
            if not self.saved:
                self.error = self.error or str(reason) or 'Save cancelled'
                self._stop.set()

    def finish(self, success, *, end_reason=None, keep_failed=False, final_observation=None, source_errors=None):
        if not self._stop.is_set():
            self._end_reason = end_reason or ('success' if success else None)
            self._final_observation = final_observation
            self._source_errors = source_errors
            self._success = bool(success)
            self._keep_failed = bool(keep_failed)
            self._stop.set()

    def close(self):
        self.finish(False)
        # Explicit preview exports can exceed a minute on long episodes.
        self._thread.join(None if self.tactile_preview or self.depth_preview else 60)
        if self._thread.is_alive():
            message = f'Episode writer still running: {self.partial}'
            self.fail(message)
            if not self.saved:
                raise RuntimeError(message)

    def _write(self):
        import numcodecs
        import zarr
        # Keep compression workers from competing with PhysX/control threads.
        numcodecs.blosc.set_nthreads(1)
        encoders = ExitStack()
        writers, arrays, depth_arrays = {}, {}, {}
        root = None
        try:
            quality = EpisodeQuality(self.metadata, self.fps)
            root = zarr.open_group(str(self.partial / 'episode.zarr'), mode='w')
            root.attrs['metadata_file'] = METADATA_REFERENCE
            root.create_group('data')
            compressor = numcodecs.Blosc(cname='zstd', clevel=1, shuffle=numcodecs.Blosc.BITSHUFFLE)
            camera_keys = None
            image_shapes, depth_bounds = {}, {}
            field_batch = []
            def flush_fields():
                if not field_batch:
                    return
                started = time.perf_counter()
                for name, target in arrays.items():
                    target.append(np.stack([fields[name] for fields in field_batch]), axis=0)
                field_batch.clear()
                self.timings['zarr_fields'] += time.perf_counter() - started

            previous_clocks = None
            while not self._stop.is_set() or not self._queue.empty():
                if self._stop.is_set() and not (self._success or self._keep_failed):
                    break
                try:
                    fields, images, depths = self._queue.get(timeout=.02)
                except queue.Empty:
                    continue
                if arrays and set(fields) != set(arrays):
                    raise ValueError('Episode fields changed during collection')
                if camera_keys is None:
                    camera_keys = set(images)
                    if camera_keys != (set() if self.metadata.get('rgb_capture') == 'deferred_to_replay' else set(self.metadata['camera_paths'])):
                        raise ValueError('Camera streams differ from episode metadata')
                    if self.metadata.get('save_depth') and not camera_keys:
                        raise ValueError('Depth capture requires recorded cameras')
                    (self.partial / 'videos').mkdir()
                if set(images) != camera_keys:
                    raise ValueError('A synchronized camera frame is missing')
                validate_fields(fields, self.schema)
                previous_clocks = validate_sensor_timing(fields, self.metadata,
                                                         previous_clocks=previous_clocks)
                started = time.perf_counter()
                for name, value in fields.items():
                    value = np.asarray(value)
                    if value.dtype.kind not in 'biuf':
                        raise TypeError(f'{name}: fixed numeric arrays required')
                    if name not in arrays:
                        # One full map per chunk; short low-dim chunks stay small.
                        length = 1 if value.nbytes > 65536 else 64
                        arrays[name] = root.create_dataset(field_path(name, schema=self.schema), shape=(0, *value.shape),
                                                          chunks=(length, *value.shape), dtype=value.dtype,
                                                          compressor=compressor)
                    target = arrays[name]
                    if target.shape[1:] != value.shape or target.dtype != value.dtype:
                        raise ValueError(f'{name}: array shape or dtype changed')
                self.timings['zarr_fields'] += time.perf_counter() - started
                # Bound the extra buffer to a few numeric frames. Video frames
                # still stream immediately; no entire episode stays in memory.
                field_batch.append(fields)
                if len(field_batch) == self.field_batch_size:
                    flush_fields()
                started = time.perf_counter()
                for name, image in images.items():
                    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                        raise ValueError(f'{name}: expected uint8 RGB HWC')
                    height, width = image.shape[:2]
                    if name not in writers:
                        writers[name] = encoders.enter_context(rgb_encoder(
                            self.partial / 'videos' / f'{name}.mp4', (width, height),
                            self.fps, self.crf, self.preset))
                        image_shapes[name] = image.shape
                    if image.shape != image_shapes[name]:
                        raise ValueError(f'{name}: camera resolution changed')
                    writers[name](np.ascontiguousarray(image))
                self.timings['rgb_encoder_feed'] += time.perf_counter() - started
                started = time.perf_counter()
                if set(depths) != (camera_keys if self.metadata.get('save_depth') else set()):
                    raise ValueError('Missing depth frame or inconsistent depth camera streams')
                for name, depth in depths.items():
                    depth = np.asarray(depth)
                    if depth.dtype != np.float32 or depth.shape != image_shapes[name][:2]:
                        raise ValueError(f'{name}: expected float32 depth matching RGB height/width')
                    if name not in depth_arrays:
                        depth_arrays[name] = root.create_dataset(f'data/depths/{name}', shape=(0, *depth.shape),
                            chunks=(1, *depth.shape), dtype='f4', compressor=compressor)
                        depth_bounds[name] = (float('inf'), -float('inf'))
                    depth_arrays[name].append(depth[None], axis=0)
                    if self.depth_preview:
                        valid = depth[np.isfinite(depth) & (depth > 0)]
                        if valid.size:
                            lo, hi = depth_bounds[name]
                            depth_bounds[name] = min(lo, float(valid.min())), max(hi, float(valid.max()))
                self.timings['depth_store'] += time.perf_counter() - started
                quality.add(fields, depths)
                self.frames += 1
            if (self._success or self._keep_failed) and not self.error:
                flush_fields()  # Includes the final partial batch, before publication.
            started = time.perf_counter()
            encoders.close()
            self.timings['rgb_encoder_flush'] += time.perf_counter() - started
            if (self._success or self._keep_failed) and not self.error:
                if self.frames == 0 or self.frames != self.submitted or self.dropped:
                    raise ValueError('Cannot publish an empty or incomplete episode')
                if self._final_observation is None:
                    raise ValueError('Episode requires a final observation')
                final_fields, final_images, final_depths = self._final_observation
                if final_images or final_depths:
                    raise ValueError('Final observation must contain only numeric state, without RGB/depth')
                validate_fields(final_fields, self.schema, final=True)
                validate_final_fields(arrays, final_fields, self.schema)
                for name, value in final_fields.items():
                    if np.asarray(value).shape != arrays[name].shape[1:] or np.asarray(value).dtype != arrays[name].dtype:
                        raise ValueError(f'{name}: final dtype/shape differs from transitions')
                timestamps = arrays['timestamp'][:]
                durations, counts = action_timing(timestamps, final_fields['timestamp'],
                                                  self.metadata['physics_hz'], self.fps)
                sim_times = validate_simulation_times(arrays['sim_time'][:], final_fields['sim_time'], durations)
                if 'physics_step_count' in arrays and not np.array_equal(arrays['physics_step_count'][:], counts):
                    raise ValueError('Control counts disagree with observation timestamps')
                if 'reset_recipe' in self.metadata:
                    validate_reset_recipe(self.metadata['reset_recipe'])
                    if self._initialization is None:
                        raise ValueError('Reset recipe requires initialization/prelude history')
                if self._initialization is not None:
                    validate_prelude(self._initialization, physics_hz=self.metadata['physics_hz'],
                                     first_sim_time=sim_times[0],
                                     active_sides=validate_semantic_metadata(self.metadata))
                    write_initialization(root, self._initialization, compressor)
                root.create_group('final_observation')
                for key, value in final_fields.items():
                    root.create_dataset(field_path(key, final=True, schema=self.schema),
                                        data=np.asarray(value), compressor=compressor)
                success, _ = outcome_flags(self._end_reason, replay=bool(self.metadata.get('replay')))
                if success != self._success:
                    raise ValueError('End reason disagrees with requested success')
                if 'success_sim_time' in self.metadata:
                    from .outcome import locate_success
                    location = locate_success(self.metadata['success_sim_time'], sim_times,
                                              np.r_[timestamps, final_fields['timestamp']])
                    if success and location is None:
                        raise ValueError('Successful episode requires a first success simulation time')
                summary = quality.finish(final_fields)
                if self._source_errors is not None:
                    summary['source_errors'] = self._source_errors
                previews = {}
                if self.tactile_preview:
                    if 'tactile' not in arrays:
                        raise ValueError('Tactile preview requires recorded tactile observations')
                    started = time.perf_counter()
                    previews['tactile'] = tactile_video(self.partial, arrays['tactile'], self.fps, self.crf, self.preset)
                    self.timings['tactile_preview'] = time.perf_counter() - started
                if self.depth_preview:
                    started = time.perf_counter()
                    previews['depth'] = {name: depth_video(self.partial, name, arr, depth_bounds[name],
                        self.fps, self.crf, self.preset) for name, arr in depth_arrays.items()}
                    self.timings['depth_preview'] = time.perf_counter() - started
                info = dict(self.metadata, frames=self.frames, dropped_frames=self.dropped,
                            end_reason=self._end_reason, success=self._success, quality=summary,
                            writer_stage_seconds=self.timings.copy(),
                            preview_videos=previews,
                            data_fps=self.fps,
                            image_shapes={name: list(shape) for name, shape in image_shapes.items()},
                            video_encoding=dict(codec='libx264', crf=self.crf, preset=self.preset, pixel_format='yuv420p'))
                info['features'] = {name: feature_metadata(name, array, self.schema)
                    for name, array in arrays.items()}
                if depth_arrays:
                    info['depth'] = dict(path='data/depths/{camera}',
                        cameras=sorted(depth_arrays), dtype='float32', units='m', type='distance_to_image_plane',
                        valid_pixels='isfinite(depth) & (depth > 0)', invalid_pixels='preserved unchanged',
                        timestamps='data/timestamp', chunks='one frame per chunk', compression='Blosc Zstd lossless')
                expected = {a.path: (self.frames, *a.shape[1:]) for a in (*arrays.values(), *depth_arrays.values())}
                expected.update({field_path(name, final=True, schema=self.schema): np.shape(value)
                                 for name, value in final_fields.items()})
                if self._initialization is not None:
                    expected.update({f'initialization/{name}': a.shape for name, a in self._initialization.items()})
                validate_storage(root, expected_shapes=expected)
                validate_videos(self.partial, info, arrays)
                write_metadata(self.partial, info)
                # Cancellation can arrive during validation. Only the final rename
                # and terminal state change need to exclude fail().
                with self._publication_lock:
                    if self.error:
                        return
                    self.partial.rename(self.path)
                    self.metadata = info
                    self.saved = True
        except Exception as exc:
            self.error = self.error or f'{type(exc).__name__}: {exc}'
        finally:
            try:
                encoders.close()
            except Exception as exc:
                self.error = self.error or str(exc)
            if not self.saved:
                if self.error:
                    # A failed save is evidence, not a user-requested discard.
                    # Keep the unpublished arrays/videos for diagnosis/recovery.
                    try:
                        import json
                        try:
                            recovery_metadata = metadata_snapshot(self.metadata)
                        except (TypeError, ValueError):
                            recovery_metadata = self._initial_metadata
                        (self.partial / 'save_error.json').write_text(json.dumps(dict(
                            error=self.error, frames=self.frames, submitted=self.submitted,
                            success_requested=self._success, metadata=recovery_metadata), indent=2) + '\n')
                    except OSError:
                        pass  # Disk/permission failures must not hide the original error.
                else:
                    shutil.rmtree(self.partial, ignore_errors=True)
