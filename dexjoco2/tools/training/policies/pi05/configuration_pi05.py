"""DexJoCo1 fine-tuning recipe, separate from LeRobot's native PEFT policy."""

from dataclasses import dataclass

from lerobot.configs import PreTrainedConfig
from lerobot.policies.pi05.configuration_pi05 import PI05Config as LeRobotPI05Config


@PreTrainedConfig.register_subclass("pi05_dex")
@dataclass
class PI05Config(LeRobotPI05Config):
    tokenizer_max_length: int = 512
    expand_action: bool = False
    dexjoco1_lora: bool = True

    def __post_init__(self):
        super().__post_init__()
        if self.use_peft or (self.dexjoco1_lora and (self.train_expert_only or self.freeze_vision_encoder)):
            raise ValueError("DexJoCo1 LoRA requires use_peft=false, train_expert_only=false and freeze_vision_encoder=false.")
