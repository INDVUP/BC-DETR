# -*- coding: utf-8 -*-
"""
Defect-aware Cross-scale Fusion (DCF)

Module in this file:
- DCF: Defect-aware Cross-scale Fusion
"""

from __future__ import annotations

import torch
import torch.nn as nn

try:
    from ultralytics.nn.modules.conv import Conv
except Exception as exc:
    raise ImportError(
        "This module is designed for an Ultralytics-based detection framework. "
        "Please install Ultralytics and make sure Conv can be imported."
    ) from exc


class SEBlock(nn.Module):
    """Squeeze-and-excitation channel recalibration."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden_channels = max(channels // reduction, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(self.avg_pool(x))


class SpatialAttention(nn.Module):
    """Spatial attention used after SE recalibration."""

    def __init__(self, channels: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv2d(channels, 1, kernel_size=7, stride=1, padding=3, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.attn(x)


class DCF(nn.Module):
    """
    Defect-aware Cross-scale Fusion.

    Given two spatially aligned adjacent feature maps, DCF performs channel
    alignment, SE recalibration, spatial attention, learnable channel-wise cross
    compensation, and final concatenation.
    """

    def __init__(self, inc, reduction: int = 16, init_value: float = 1.0):
        super().__init__()

        if inc is None or len(inc) != 2:
            raise ValueError("DCF expects inc to be a two-element channel list, e.g., [c0, c1].")

        c0, c1 = int(inc[0]), int(inc[1])
        self.c = c1

        self.adjust_conv = Conv(c0, c1, k=1) if c0 != c1 else nn.Identity()

        self.se = SEBlock(c1 * 2, reduction=reduction)
        self.spatial_attention = SpatialAttention(c1 * 2)

        self.fuse_conv = nn.Sequential(
            nn.Conv2d(c1 * 2, c1 * 2, kernel_size=1, stride=1, padding=0, bias=True),
            nn.GELU(),
        )

        self.alpha = nn.Parameter(torch.ones(1, c1, 1, 1) * init_value)
        self.beta = nn.Parameter(torch.ones(1, c1, 1, 1) * init_value)

    def forward(self, x) -> torch.Tensor:
        x0, x1 = x

        x0 = self.adjust_conv(x0)
        x_joint = torch.cat([x0, x1], dim=1)

        x_joint = self.se(x_joint)
        x_joint = self.spatial_attention(x_joint)
        x_joint = self.fuse_conv(x_joint)

        x1w, x0w = torch.split(x_joint, [x0.size(1), x1.size(1)], dim=1)

        x0_out = x0 + self.alpha * x1w
        x1_out = x1 + self.beta * x0w

        return torch.cat([x0_out, x1_out], dim=1)


__all__ = ["SEBlock", "SpatialAttention", "DCF"]
