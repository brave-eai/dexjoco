from dataclasses import dataclass, field
import math

from lerobot.configs import PreTrainedConfig

from tools.training.common.policy_contract import MODES, TACMAP_ENCODING, tactile_keys
from ..pi05.configuration_pi05 import PI05Config


@PreTrainedConfig.register_subclass("pi05_deform")
@dataclass
class PI05DeformConfig(PI05Config):
    """Configuration for π0.5 with a ResNet18 tactile encoder."""

    deform_keys: list[str] = field(default_factory=list)
    tokens_per_finger: int = 1
    tactile_encoding: str = "mm"
    deform_depth_scale_mm: float = 15.0
    deform_dropout: float = 0.3

    def __post_init__(self):
        super().__post_init__()
        if self.tactile_encoding not in ("mm", TACMAP_ENCODING):
            raise ValueError("Unsupported PI05 deformation map encoding")
        if self.deform_keys and self.deform_keys not in [tactile_keys(sides) for sides in MODES.values()]:
            raise ValueError("Expected right or right-then-left finger maps in canonical order")
        if self.use_relative_actions or self.use_visual_memory or self.use_proprioceptive_memory or self.n_obs_steps != 1:
            raise ValueError("pi05_deform requires one current observation and absolute actions")
        if self.tokens_per_finger < 1 or not 0 <= self.deform_dropout < 1:
            raise ValueError("Invalid tokens_per_finger or deform_dropout")
        if not math.isfinite(self.deform_depth_scale_mm) or self.deform_depth_scale_mm <= 0:
            raise ValueError("deform_depth_scale_mm must be finite and positive")
