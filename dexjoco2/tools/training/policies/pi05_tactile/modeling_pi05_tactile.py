from ..pi05.modeling_pi05_dex import PI05DexPolicy
from .configuration_pi05_tactile import PI05TactileConfig


class PI05TactilePolicy(PI05DexPolicy):
    config_class = PI05TactileConfig
    name = "pi05_tactile"
