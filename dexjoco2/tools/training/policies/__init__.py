"""Register project policies with the LeRobot factory."""

LEGACY_POLICY_TYPES = {
    "act_tac": "act_deform",
    "act-tac": "act_deform",
    "act_univtac": "act_deform",
    "pi05_tactile": "pi05_wrench",
}


def register_policies():
    from lerobot import policies  # noqa: F401
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.utils.import_utils import register_third_party_plugins

    from tools.training.common import arm_mask  # noqa: F401 - register checkpoint processor
    from .act_deform import configuration_act_deform  # noqa: F401
    from .diffusion_deform import configuration_diffusion_deform  # noqa: F401
    from .pi05 import configuration_pi05  # noqa: F401
    from .pi05_deform import configuration_pi05_deform  # noqa: F401
    from .pi05_wrench import configuration_pi05_wrench  # noqa: F401

    # Draccus serializes the first registered name. Add read aliases last.
    choices = PreTrainedConfig.get_known_choices()
    for old, current in LEGACY_POLICY_TYPES.items():
        # Some local LeRobot builds pre-register this alias before the canonical
        # name. Reinsert it last so Draccus writes act_deform on the next save.
        if old == "act_univtac" and old in choices and choices[old].__module__.startswith("lerobot."):
            choices.pop(old)
        if old not in choices:
            PreTrainedConfig.register_subclass(old, PreTrainedConfig.get_choice_class(current))
    register_third_party_plugins()
