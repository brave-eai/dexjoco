"""Register project policies with the LeRobot factory."""


def register_policies():
    from lerobot import policies  # noqa: F401
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.utils.import_utils import register_third_party_plugins

    if "act_tac" not in PreTrainedConfig.get_known_choices():
        import tools.training.policies.act_tac.configuration_act_tac  # noqa: F401
    from .pi05 import configuration_pi05_dex  # noqa: F401
    from .pi05_tactile import configuration_pi05_tactile  # noqa: F401
    register_third_party_plugins()
