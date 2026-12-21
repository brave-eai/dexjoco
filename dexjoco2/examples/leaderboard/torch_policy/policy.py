"""Single shared model for one or two hands, with a sibling module and a local configuration."""

import json
from pathlib import Path

from dexjoco2_common.leaderboard import Policy, serve


class TorchPolicy(Policy):
    def __init__(self):
        from model import make_model
        config = json.loads(Path(__file__).with_name("config.json").read_text())
        self.model = make_model(config).to(self.device).eval()

    def predict(self, observation):
        import torch
        with torch.inference_mode():
            state = torch.tensor(observation.state, device=self.device)
            return self.model(state.reshape(-1, 31)).flatten().cpu().numpy()


if __name__ == "__main__":
    serve(TorchPolicy)
