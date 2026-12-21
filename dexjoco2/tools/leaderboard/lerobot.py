"""Model-side adapter for local hand-first, midpoint-frame LeRobot checkpoints."""

import os
from pathlib import Path
import sys

from dexjoco2_common.leaderboard.service import serve


class LeRobotPolicy:
    def __init__(self, checkpoint):
        import numpy as np
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors
        from tools.training.policies import register_policies

        register_policies()
        self.np, self.torch = np, torch
        cfg = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
        cfg.device = os.environ.get("DEXJOCO_POLICY_DEVICE", "cpu")
        if hasattr(cfg, "pretrained_backbone_weights"):
            cfg.pretrained_backbone_weights = None  # The full weights are already in the checkpoint.
        self.features = {k: tuple(f.shape) for k, f in cfg.input_features.items()}
        self.dim, = cfg.output_features["action"].shape
        if self.dim not in (31, 62) or self.features.get("observation.state") != (self.dim,):
            raise ValueError("Expected hand-first 31D or 62D state and action features")
        self.model = get_policy_class(cfg.type).from_pretrained(
            checkpoint, config=cfg, strict=True, local_files_only=True, trust_remote_code=False).eval()
        self.pre, self.post = make_pre_post_processors(
            cfg, pretrained_path=checkpoint, trust_remote_code=False,
            preprocessor_overrides={"device_processor": {"device": cfg.device}})

    def configure(self, hello):
        if hello["tactile_hz"] or any(k != "observation.state" and not k.startswith("observation.images.")
                                      for k in self.features):
            raise ValueError("The initial LeRobot adapter supports RGB and proprioception")

    def reset(self, reset):
        from tools.training.common.arm_mask import ArmMask

        self.active = 31 * len(reset["sides"])
        if self.active > self.dim:
            raise ValueError("A right-only model cannot control two arms")
        self.instruction = reset["instruction"]
        self.np.random.seed(reset["policy_seed"])
        self.torch.manual_seed(reset["policy_seed"])
        for component in (self.model, self.pre, self.post):
            component.reset()
        for step in self.pre.steps:
            if isinstance(step, ArmMask):
                if step.wrists_first:
                    raise ValueError("Legacy wrist-first checkpoint")
                step.right_only = self.active < self.dim

    def act(self, header, buffers):
        torch = self.torch
        x = torch.zeros(1, self.dim)
        x[0, :self.active] = torch.frombuffer(bytearray(buffers["proprioception"]), dtype=torch.float32)
        batch = {"observation.state": x, "task": [self.instruction]}
        for key, shape in self.features.items():
            if key == "observation.state":
                continue
            name = key.removeprefix("observation.images.")
            if name not in ("ego", "wrist_left", "wrist_right") or shape != (3, 480, 640):
                raise ValueError(f"Unsupported camera feature {key}: {shape}")
            if name in buffers:
                image = torch.frombuffer(bytearray(buffers[name]), dtype=torch.uint8)
                batch[key] = image.view(1, 480, 640, 3).permute(0, 3, 1, 2).float().div_(255)
            else:
                batch[key] = torch.zeros(1, *shape)
        with torch.inference_mode():
            batch = self.pre(batch)
            if self.active < self.dim and "observation.state" in batch:
                batch["observation.state"][..., self.active:] = 0
            action = self.post(self.model.select_action(batch))
        if tuple(action.shape) != (1, self.dim):
            raise ValueError("Unexpected policy output shape")
        return [action[0, :self.active].tolist()]


if __name__ == "__main__":
    serve(lambda: LeRobotPolicy(Path(sys.argv[1])))
