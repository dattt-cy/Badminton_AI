"""Remove one block of BadmintonHitNetV2, the backbone shared by HitNet and MATE.

The input and output shapes stay the same, so either trainer can use an ablated model unchanged.
"""

from __future__ import annotations

import torch
from torch import nn

from ai_classifier.models.badminton_hitnet import BadmintonHitNetV2, SEBlock2D

ABLATIONS = ("full", "no_motion", "no_se", "no_tcn", "no_attention")


class _UniformAttention(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.full_like(x[:, :1], 1.0 / x.shape[-1])


def ablate(net: BadmintonHitNetV2, name: str) -> BadmintonHitNetV2:
    if name not in ABLATIONS:
        raise ValueError(f"Unknown ablation {name!r}; choose from {ABLATIONS}")
    if name == "no_motion":  # the frame-difference channels carry zeros
        net.extract_motion_channels = lambda x: torch.cat([x, torch.zeros_like(x)], dim=1)
    elif name == "no_se":
        for module in list(net.modules()):
            for key, child in list(module.named_children()):
                if isinstance(child, SEBlock2D):
                    setattr(module, key, nn.Identity())
    elif name == "no_tcn":
        net.temporal_tcn1, net.temporal_tcn2 = nn.Identity(), nn.Identity()
    elif name == "no_attention":  # plain average over the 16 steps
        net.temporal_attention = _UniformAttention()
    return net
