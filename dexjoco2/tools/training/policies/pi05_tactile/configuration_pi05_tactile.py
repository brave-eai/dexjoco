from dataclasses import dataclass

from lerobot.configs import PreTrainedConfig

from tools.training.common.policy_contract import MODES
from ..pi05.configuration_pi05_dex import PI05DexConfig


@PreTrainedConfig.register_subclass("pi05_tactile")
@dataclass
class PI05TactileConfig(PI05DexConfig):
    tactile_sides: tuple[str, ...] = ()
    tokenizer_max_length: int = 1024

    def __post_init__(self):
        super().__post_init__()
        if self.tactile_sides not in ((), *MODES.values()):
            raise ValueError("Invalid fingertip wrench side order")
        if self.use_relative_actions or self.use_visual_memory or self.use_proprioceptive_memory or self.n_obs_steps != 1:
            raise ValueError("pi05_tactile requires one current observation and absolute actions")
