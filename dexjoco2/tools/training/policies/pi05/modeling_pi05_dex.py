from lerobot.policies.pi05.modeling_pi05 import PI05Policy

from .configuration_pi05_dex import PI05DexConfig
from .openpi_lora import configure_openpi_lora


class PI05DexPolicy(PI05Policy):
    config_class = PI05DexConfig
    name = "pi05_dex"
    use_native_pretrained_loader = True

    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        if config.dexjoco1_lora:
            configure_openpi_lora(self.model)
