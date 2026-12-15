"""Wall-clock viewport recording. Never starts or advances the USD timeline."""
from __future__ import annotations

import ctypes
from datetime import datetime
import json
import math
from pathlib import Path
import queue
import threading
import time


class VideoSession:
    """Bounded asynchronous encoder; repeat the last image across missing frames."""

    def __init__(self, path: Path, fps: int = 30):
        import imageio_ffmpeg

        # Resolve the bundled executable before reporting that recording has started.
        imageio_ffmpeg.get_ffmpeg_exe()
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.started = time.monotonic()
        self.ended = None
        self.frames = 0
        self.received = 0
        self.dropped = 0
        self.error = None
        self.size = None
        self._queue = queue.Queue(maxsize=4)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._encode, name='viewport-video', daemon=True)
        self._thread.start()

    @property
    def done(self):
        return not self._thread.is_alive()

    def submit(self, rgba, timestamp):
        if self._stop.is_set() or self.error:
            return
        try:
            self._queue.put_nowait((timestamp, rgba))
            self.received += 1
        except queue.Full:
            self.dropped += 1

    def stop(self):
        if self.ended is None:
            self.ended = time.monotonic()
            self._stop.set()

    def _encode(self):
        import imageio_ffmpeg
        from PIL import Image, ImageOps

        writer = None
        previous = None
        try:
            while not self._stop.is_set() or not self._queue.empty():
                try:
                    timestamp, rgba = self._queue.get(timeout=.05)
                except queue.Empty:
                    continue
                picture = Image.fromarray(rgba).convert('RGB')
                if self.size is None:
                    # H.264 yuv420p requires even dimensions. Keep output size fixed.
                    self.size = tuple(max(2, v - v % 2) for v in picture.size)
                    writer = imageio_ffmpeg.write_frames(
                        str(self.path), self.size, fps=self.fps, codec='libx264',
                        pix_fmt_in='rgb24', pix_fmt_out='yuv420p', macro_block_size=1,
                        ffmpeg_timeout=15, output_params=['-crf', '18', '-preset', 'veryfast'],
                    )
                    writer.send(None)
                if picture.size != self.size:
                    picture = ImageOps.pad(picture, self.size, method=Image.Resampling.LANCZOS, color='black')
                current = picture.tobytes()
                slot = max(0, int((timestamp - self.started) * self.fps))
                if previous is None:
                    previous = current
                while self.frames < slot:
                    writer.send(previous)
                    self.frames += 1
                if self.frames == slot:
                    writer.send(current)
                    self.frames += 1
                previous = current
            if writer is None:
                raise RuntimeError('No viewport frames received; no video was created.')
            total = max(1, math.ceil((self.ended - self.started) * self.fps))
            while self.frames < total:
                writer.send(previous)
                self.frames += 1
        except Exception as exc:
            self.error = self.error or str(exc)
        finally:
            if writer is not None:
                try:
                    writer.close()
                except Exception as exc:
                    self.error = str(exc)
            info = dict(fps=self.fps, resolution=self.size, encoded_frames=self.frames,
                        captured_frames=self.received, queue_dropped_frames=self.dropped,
                        wall_duration_s=(self.ended or time.monotonic()) - self.started,
                        video_duration_s=self.frames / self.fps, error=self.error)
            try:
                self.path.with_suffix('.json').write_text(json.dumps(info, indent=2) + '\n')
            except Exception as exc:
                self.error = str(exc)


class ViewportRecorder:
    RESOLUTIONS = (None, (1920, 1080), (2560, 1440), (3840, 2160))

    def __init__(self, output_dir: Path, fps: int = 30, show_ui: bool = True):
        self.output_dir = Path(output_dir)
        self.fps = fps
        self.session = None
        self.recording = False
        self._viewport = None
        self.resolution_index = 1
        self._saved_viewport = None
        self._target_resolution = None
        self._pending = False
        self._pending_since = 0.
        self._next_capture = 0.
        self._capture = None
        self._message = 'Ready - records the viewport, including while simulation is paused.'
        self._window = None
        if show_ui:
            import omni.ui as ui
            self._window = ui.Window('Viewport Recording', width=400, height=220)
            with self._window.frame:
                with ui.VStack(spacing=8):
                    # Use ASCII: Kit's default UI font may lack these punctuation glyphs.
                    ui.Label('Current viewport | MP4 / 30 FPS | no hotkey', height=24)
                    self._resolution_choice = ui.ComboBox(
                        self.resolution_index, 'Follow window', '1080p - 1920 x 1080',
                        '1440p - 2560 x 1440', '4K - 3840 x 2160', height=28)
                    self._button = ui.Button('Start recording', clicked_fn=self.toggle, height=32)
                    self._status = ui.Label(self._message, word_wrap=True)
                    self._location = ui.Label(str(self.output_dir), word_wrap=True)

    def start(self, viewport=None):
        from omni.kit.viewport.utility import get_active_viewport

        if self.recording or (self.session and not self.session.done):
            return
        self._viewport = viewport if viewport is not None else get_active_viewport()
        if self._viewport is None:
            raise RuntimeError('No active viewport is available.')
        if self._window:
            self.resolution_index = self._resolution_choice.model.get_item_value_model().as_int
        self._target_resolution = self.RESOLUTIONS[self.resolution_index]
        path = self.output_dir / (datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.mp4')
        try:
            self._configure_resolution()
            self.session = VideoSession(path, self.fps)
        except Exception:
            self._restore_resolution()
            raise
        self.recording = True
        self._pending = False
        self._next_capture = 0.
        self._message = 'Recording'
        print('VIEWPORT_RECORDING_STARTED', path, flush=True)

    def _configure_resolution(self):
        if self._target_resolution is None:
            return
        from omni.kit.viewport.window import get_viewport_window_instances

        vp = self._viewport
        widget = next((w.viewport_widget for w in get_viewport_window_instances(vp.usd_context_name)
                       if w.viewport_api.id == vp.id), None)
        self._saved_viewport = dict(
            resolution=vp.full_resolution, scale=vp.resolution_scale, fill=vp.fill_frame,
            widget=widget, widget_resolution=widget.full_resolution if widget else None,
            widget_fill=widget.fill_frame if widget else None,
            expand=widget.expand_viewport if widget else None)
        # API resolution alone is overwritten when the window is resized.
        # Disable the widget's automatic sizing as well; fit the preview to the render aspect.
        vp.fill_frame = False
        vp.resolution_scale = 1.0
        if widget:
            widget.expand_viewport = False
            widget.resolution = self._target_resolution
        vp.resolution = self._target_resolution

    def _restore_resolution(self):
        saved, self._saved_viewport = self._saved_viewport, None
        if saved is None:
            return
        vp = self._viewport
        vp.resolution_scale = saved['scale']
        vp.resolution = saved['resolution']
        widget = saved['widget']
        if widget:
            widget.resolution = saved['widget_resolution']
            widget.expand_viewport = saved['expand']
            widget.fill_frame = saved['widget_fill']
        vp.fill_frame = saved['fill']

    def stop(self):
        if self.recording:
            self.recording = False
            self.session.stop()
            self._restore_resolution()
            self._message = 'Finishing video...'

    def toggle(self):
        try:
            if self.recording:
                self.stop()
            else:
                self.start()
        except Exception as exc:
            self._message = 'Recording error: ' + str(exc)

    def update(self):
        """Call on the UI thread on both the playing and paused paths."""
        now = time.monotonic()
        if self.recording:
            if self.session.error:
                self.stop()
            elif self._pending and now - self._pending_since > 10:
                self.session.error = 'Viewport capture timed out.'
                self.stop()
            elif not self._pending and now >= self._next_capture:
                from omni.kit.viewport.utility import capture_viewport_to_buffer
                session = self.session
                self._pending = True
                self._pending_since = now
                self._next_capture = now + 1 / self.fps

                def receive(buffer, buffer_size, width, height, byte_format):
                    if session is not self.session:
                        return
                    try:
                        if not self.recording:
                            return
                        if self._target_resolution and (width, height) != self._target_resolution:
                            # Resize/readback is asynchronous. Never let a stale low-resolution
                            # frame determine the encoded video's dimensions.
                            if time.monotonic() - session.started > 10:
                                raise RuntimeError('Viewport did not reach the requested recording resolution.')
                            return
                        import numpy as np
                        rgba8 = any(name in str(byte_format) for name in ('R8G8B8A8', 'RGBA8'))
                        if buffer_size != width * height * 4 or not rgba8:
                            raise RuntimeError(f'Unsupported viewport buffer: {byte_format}, {buffer_size} bytes')
                        # The GPU readback capsule is valid only during this callback.
                        get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
                        get_pointer.restype = ctypes.c_void_p
                        get_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
                        address = get_pointer(buffer, None)
                        pixels = np.ctypeslib.as_array((ctypes.c_uint8 * buffer_size).from_address(address))
                        session.submit(pixels.reshape(height, width, 4).copy(), time.monotonic())
                    except Exception as exc:
                        session.error = str(exc)
                    finally:
                        self._pending = False
                try:
                    self._capture = capture_viewport_to_buffer(self._viewport, receive)
                except Exception as exc:
                    self._pending = False
                    session.error = str(exc)
                    self.stop()
        if self.session:
            if self.session.done:
                self._message = ('Recording error: ' + self.session.error if self.session.error
                                 else 'Saved: ' + self.session.path.name)
            elif self.recording:
                self._message = f'Recording {now - self.session.started:.1f}s | {self.session.received} captured frames'
        if self._window:
            self._status.text = self._message
            self._button.text = 'Stop recording' if self.recording else 'Start recording'
            self._button.enabled = self.recording or not self.session or self.session.done
            self._resolution_choice.enabled = not self.recording and (not self.session or self.session.done)

    def close(self):
        self.stop()
        if self.session:
            self.session._thread.join()
            print('VIEWPORT_RECORDING_ERROR' if self.session.error else 'VIEWPORT_RECORDING_SAVED',
                  self.session.error or self.session.path, flush=True)
        if self._window:
            self._window.destroy()
            self._window = None
