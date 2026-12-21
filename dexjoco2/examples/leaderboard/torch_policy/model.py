"""Identity weights for a reproducible smoke test."""

import torch


def make_model(config):
    width = config["features_per_side"]
    layer = torch.nn.Linear(width, width, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.eye(width))
    return layer
