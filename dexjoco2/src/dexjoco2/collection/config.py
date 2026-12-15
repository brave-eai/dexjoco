"""Immutable settings consumed by collection, metadata and its display."""
from dataclasses import dataclass
import math
from pathlib import Path


@dataclass(frozen=True, kw_only=True)
class CollectionConfig:
    out_dir: Path
    rendering_mode: str
    haptic_address: str
    data_fps: float = 30.
    start_delay: float = 2.
    successes_needed: int = 0
    post_success_seconds: float = 1.
    defer_rgb: bool = True
    debug: bool = False
    headless: bool = True
    save_depth: bool = False

    def __post_init__(self) -> None:
        if not math.isfinite(self.data_fps) or self.data_fps <= 0:
            raise ValueError('data_fps must be positive and finite')
        for name in ('start_delay', 'post_success_seconds'):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be nonnegative and finite')
        if type(self.successes_needed) is not int or self.successes_needed < 0:
            raise ValueError('successes_needed must be a nonnegative integer')
        if self.defer_rgb and self.save_depth:
            raise ValueError('Online depth requires --record-rgb --save-depth; otherwise use --save-depth during replay')
