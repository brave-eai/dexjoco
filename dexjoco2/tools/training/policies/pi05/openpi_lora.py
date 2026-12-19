"""LoRA for the PaliGemma language model and the Gemma action expert."""

import torch
from torch import nn
from torch.nn import functional as F


class OpenPiProjection(nn.Module):
    def __init__(self, linear, rank, heads=1, output_attention=False):
        super().__init__()
        self.weight = linear.weight
        self.bias = linear.bias
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.heads = heads
        self.output_attention = output_attention
        width_in = linear.in_features // heads if output_attention else linear.in_features
        width_out = linear.out_features if output_attention else linear.out_features // heads
        self.lora_a = nn.Parameter(torch.empty(heads, width_in, rank, device=linear.weight.device))
        self.lora_b = nn.Parameter(torch.empty(heads, rank, width_out, device=linear.weight.device))
        nn.init.normal_(self.lora_a, std=0.01)
        nn.init.normal_(self.lora_b, std=0.01)

    def forward(self, x):
        base = F.linear(x, self.weight, self.bias)
        a, b = self.lora_a.to(x.dtype), self.lora_b.to(x.dtype)
        if self.heads == 1:
            delta = (x @ a[0]) @ b[0]
        elif self.output_attention:
            # OpenPI computes the o_proj update as (sum_h x_h @ A_h) @ (sum_h B_h).
            delta = (x @ a.flatten(0, 1)) @ b.sum(dim=0)
        else:
            mid = torch.einsum("...d,ndr->...nr", x, a)
            delta = torch.einsum("...nr,nrh->...nh", mid, b).flatten(-2)
        return base + delta


def configure_openpi_lora(model):
    backbone = model.paligemma_with_expert
    backbone.paligemma.lm_head.requires_grad_(False)
    for tower, rank in ((backbone.paligemma.model.language_model, 16), (backbone.gemma_expert, 32)):
        tower.requires_grad_(False)
        layers = tower.model.layers if tower is backbone.gemma_expert else tower.layers
        for layer in layers:
            attn = layer.self_attn
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                linear = getattr(attn, name)
                is_output = name == "o_proj"
                head_width = linear.in_features if is_output else linear.out_features
                setattr(attn, name, OpenPiProjection(linear, rank, head_width // attn.head_dim, is_output))
            for name in ("gate_proj", "up_proj", "down_proj"):
                setattr(layer.mlp, name, OpenPiProjection(getattr(layer.mlp, name), rank))
