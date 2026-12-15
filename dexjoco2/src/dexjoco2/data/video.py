"""Streaming MP4 output and strict checks for recorded RGB and preview streams."""
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
import subprocess
import tempfile


def _encoded_rate(fps):
    return f'{fps:.2f}'


@contextmanager
def rgb_encoder(path, size, fps, crf, preset):
    """Own the FFmpeg process so a failed flush cannot look like a successful save."""
    import imageio_ffmpeg

    width, height = size
    if min(size) < 2 or width % 2 or height % 2:
        raise ValueError(f'{path}: H.264 resolution must have positive even dimensions')
    command = [imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-y',
               '-f', 'rawvideo', '-s', f'{width}x{height}', '-pix_fmt', 'rgb24',
               '-r', _encoded_rate(fps), '-i', '-', '-an', '-vcodec', 'libx264',
               '-pix_fmt', 'yuv420p', '-crf', str(crf), '-preset', preset, '-threads', '1', str(path)]
    # A pipe for unread stderr can block a busy encoder before it consumes stdin.
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors)
        try:
            with process.stdin:
                yield process.stdin.write
        except BrokenPipeError as exc:
            raise RuntimeError(f'{path}: FFmpeg stopped accepting frames') from exc
        finally:
            try:
                status = process.wait(timeout=30)
            except subprocess.TimeoutExpired as exc:
                process.kill()
                process.wait()
                raise RuntimeError(f'{path}: FFmpeg encoder timed out') from exc
            if status:
                errors.seek(0)
                detail = errors.read(2048).decode(errors='replace').strip()
                raise RuntimeError(f'{path}: FFmpeg encoder exited with status {status}: {detail}')


def validate_video(path, size, frames, fps):
    """Decode every frame without resampling or sending pixel buffers to Python."""
    import imageio_ffmpeg

    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f'Missing or empty video: {path}')
    # Preserve input timestamps and time base. Rounding frames to the output
    # frame rate could otherwise hide gaps or duplicate presentation times.
    command = [imageio_ffmpeg.get_ffmpeg_exe(), '-nostdin', '-v', 'error', '-xerror', '-copyts',
               '-err_detect', 'explode', '-threads', '1', '-i', str(path), '-map', '0:v:0',
               '-vsync', '0', '-enc_time_base', '-1', '-frames:v', str(frames + 1),
               '-threads', '1', '-f', 'framecrc', '-']
    result = subprocess.run(command, capture_output=True, text=True, errors='replace')
    if result.returncode or result.stderr.strip():
        raise ValueError(f'{path}: video decode failed: {result.stderr.strip()[:2048]}')
    lines = result.stdout.splitlines()
    records = [line for line in lines if line.startswith('0,')]
    actual = len(records)
    expected = f'{size[0]}x{size[1]}'
    dimensions = [line.split(':', 1)[1].strip() for line in lines if line.startswith('#dimensions 0:')]
    if dimensions != [expected] or actual != frames:
        raise ValueError(f'{path}: expected {frames} frames at {expected}, got {actual} at {dimensions}')
    # framecrc reports stream, DTS, PTS, duration, byte count and checksum.
    # Match the same two-decimal rate passed to the encoder, within half a tick.
    try:
        time_base = Fraction(next(line.split(':', 1)[1].strip() for line in lines if line.startswith('#tb 0:')))
        period = float(1 / (time_base * Fraction(_encoded_rate(fps))))
        for row, record in enumerate(records):
            pts, duration = map(int, record.split(',')[2:4])
            if abs(pts - row * period) > .5 or abs(duration - period) > 1:
                raise ValueError(f'frame {row}, PTS {pts}, duration {duration}, time base {time_base}')
    except (ValueError, StopIteration, ZeroDivisionError) as exc:
        raise ValueError(f'{path}: invalid video timing for {fps} fps: {exc}') from exc


def validate_videos(directory, metadata, data):
    """Only require streams declared by this episode, including requested previews."""
    directory = Path(directory) / 'videos'
    frames = metadata['frames']
    fps = metadata['data_fps']
    shapes = metadata.get('image_shapes', {})
    for name, shape in shapes.items():
        validate_video(directory / f'{name}.mp4', (shape[1], shape[0]), frames, fps)
    previews = metadata.get('preview_videos', {})
    if 'tactile' in previews:
        height, width = data['tactile'].shape[-2:]
        validate_video(directory / 'tactile.mp4', (width * 5, height * 2), frames, fps)
    for name in previews.get('depth', {}):
        height, width, _ = shapes[name]
        validate_video(directory / f'{name}_depth.mp4', (width, height), frames, fps)
