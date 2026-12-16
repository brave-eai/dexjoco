from lerobot.policies.pi05.modeling_pi05 import PI05Policy as LeRobotPI05Policy

from .configuration_pi05 import PI05Config
from .openpi_lora import configure_openpi_lora


class PI05Policy(LeRobotPI05Policy):
    config_class = PI05Config
    name = "pi05_dex"
    use_native_pretrained_loader = True

    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        if config.dexjoco1_lora:
            configure_openpi_lora(self.model)
