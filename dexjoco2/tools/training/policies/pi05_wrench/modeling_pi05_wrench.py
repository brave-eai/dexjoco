from ..pi05.modeling_pi05 import PI05Policy
from .configuration_pi05_wrench import PI05WrenchConfig


class PI05WrenchPolicy(PI05Policy):
    config_class = PI05WrenchConfig
    name = "pi05_wrench"
