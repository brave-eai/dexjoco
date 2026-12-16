"""Train and live evaluation share the same normalized single-frame state prompt."""

from dataclasses import dataclass

import torch
from lerobot.lerobot_types import TransitionKey
from lerobot.policies.pi05.processor_pi05 import Pi05PrepareStateTokenizerProcessorStep
from lerobot.processor import ProcessorStepRegistry
from lerobot.utils.constants import OBS_STATE

from tools.training.common.policy_contract import WRENCH_SHAPE
from ..pi05.processor_pi05_dex import make_pi05_dex_pre_post_processors


@ProcessorStepRegistry.register(name="dexjoco_pi05_wrench_prompt")
@dataclass
class WrenchPrompt(Pi05PrepareStateTokenizerProcessorStep):
    sides: tuple[str, ...] = ()

    def get_config(self):
        return {"sides": list(self.sides), "max_state_dim": self.max_state_dim}

    def __call__(self, transition):
        obs = dict(transition[TransitionKey.OBSERVATION])
        robot = obs[OBS_STATE]
        if tuple(self.sides) not in (("right",), ("left",), ("right", "left")):
            raise ValueError("Missing or unordered PI05 tactile sides")
        if robot.ndim != 2 or robot.shape[1] != 31 * len(self.sides):
            raise ValueError(f"Invalid robot state shape {robot.shape}")
        parts = [robot]
        for side in self.sides:
            wrench = obs.pop(f"observation.finger_wrench.{side}", None)
            if wrench is None or wrench.shape != (len(robot), *WRENCH_SHAPE):
                raise ValueError(f"Missing or invalid {side} finger wrench")
            parts.append(wrench.flatten(1))
        state = torch.cat(parts, dim=1)
        if state.shape[1] > self.max_state_dim or not torch.isfinite(state).all():
            raise ValueError("PI05 tactile state exceeds capacity or contains nonfinite values")
        obs[OBS_STATE] = state
        return super().__call__({**transition, TransitionKey.OBSERVATION: obs})


def make_pi05_tactile_pre_post_processors(config, dataset_stats=None):
    pre, post = make_pi05_dex_pre_post_processors(config, dataset_stats)
    index = next(i for i, step in enumerate(pre.steps) if isinstance(step, Pi05PrepareStateTokenizerProcessorStep))
    pre.steps[index] = WrenchPrompt(max_state_dim=config.max_state_dim, sides=config.tactile_sides)
    return pre, post
