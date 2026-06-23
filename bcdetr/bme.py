# -*- coding: utf-8 -*-
"""
Boundary-aware Micro-defect Enhancement (BME)

Modules in this file:
- BME: Boundary-aware Micro-defect Enhancement
- BRU: Boundary Refinement Unit
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from ultralytics.nn.modules.conv import Conv
    from ultralytics.nn.modules.block import C2f
except Exception as exc:
    raise ImportError(
        "This module is designed for an Ultralytics-based detection framework. "
        "Please install Ultralytics and make sure Conv and C2f can be imported."
    ) from exc


class EdgeEnhancer(nn.Module):
    """Local high-frequency edge-response enhancer."""

    def __init__(self, channels: int):
        super().__init__()
        self.pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        self.edge_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        edge = x - self.pool(x)
        edge = torch.sigmoid(self.edge_conv(edge))
        return x + edge


class BRU(nn.Module):
    """
    Boundary Refinement Unit.

    Each BRU combines a local 3x3 convolution branch with parallel multi-scale
    edge-enhancement branches using adaptive average pooling sizes 3, 6, 9, and 12.
    """

    def __init__(self, channels: int, bins=(3, 6, 9, 12)):
        super().__init__()
        self.channels = channels
        self.bins = tuple(bins)
        branch_channels = max(channels // len(self.bins), 1)

        self.local_conv = Conv(channels, channels, 3)

        self.scale_branches = nn.ModuleList()
        self.edge_enhancers = nn.ModuleList()
        for bin_size in self.bins:
            self.scale_branches.append(
                nn.Sequential(
                    nn.AdaptiveAvgPool2d((bin_size, bin_size)),
                    Conv(channels, branch_channels, 1),
                    Conv(branch_channels, branch_channels, 3, g=branch_channels),
                )
            )
            self.edge_enhancers.append(EdgeEnhancer(branch_channels))

        self.final_conv = Conv(channels + branch_channels * len(self.bins), channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2:]
        outputs = [self.local_conv(x)]

        for branch, enhancer in zip(self.scale_branches, self.edge_enhancers):
            y = branch(x)
            y = F.interpolate(y, size=(h, w), mode="bilinear", align_corners=True)
            outputs.append(enhancer(y))

        return self.final_conv(torch.cat(outputs, dim=1))


class BME(C2f):
    """
    Boundary-aware Micro-defect Enhancement.

    BME follows a C2f-style progressive aggregation mechanism. The transformation
    blocks inside the aggregation path are replaced with BRUs to enhance
    topology-sensitive boundary cues.
    """

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, g: int = 1, e: float = 0.5):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(BRU(self.c, bins=(3, 6, 9, 12)) for _ in range(n))


__all__ = ["EdgeEnhancer", "BRU", "BME"]
