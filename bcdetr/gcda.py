# -*- coding: utf-8 -*-
"""
Gated Context-guided Defect Attention (GCDA)

Modules in this file:
- GCDA: Gated Context-guided Defect Attention
- FasterCGLU: partial convolution + CGLU + DropPath residual block
"""

from __future__ import annotations

import torch
import torch.nn as nn

try:
    from ultralytics.nn.modules.conv import Conv, DWConv
except Exception as exc:
    raise ImportError(
        "This module is designed for an Ultralytics-based detection framework. "
        "Please install Ultralytics and make sure Conv and DWConv can be imported."
    ) from exc


def drop_path(x: torch.Tensor, drop_prob: float = 0.0, training: bool = False) -> torch.Tensor:
    """Drop paths per sample."""
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    return x.div(keep_prob) * random_tensor


class DropPath(nn.Module):
    """Stochastic depth."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return drop_path(x, self.drop_prob, self.training)


class PartialConv3(nn.Module):
    """
    Partial 3x3 convolution for efficient spatial mixing.

    A subset of channels is processed by a 3x3 convolution, while the remaining
    channels are kept as an identity pathway.
    """

    def __init__(self, channels: int, n_div: int = 4, forward_type: str = "split_cat"):
        super().__init__()
        if n_div <= 0:
            raise ValueError("n_div must be a positive integer.")

        self.channels = channels
        self.n_div = n_div
        self.forward_type = forward_type
        self.conv_channels = channels // n_div
        self.identity_channels = channels - self.conv_channels

        if self.conv_channels <= 0:
            raise ValueError("channels must be no smaller than n_div.")

        self.partial_conv = nn.Conv2d(self.conv_channels, self.conv_channels, 3, 1, 1, bias=False)

        if forward_type not in {"split_cat", "slicing"}:
            raise ValueError(f"Unsupported forward_type: {forward_type}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.forward_type == "slicing":
            x = x.clone()
            x[:, : self.conv_channels, :, :] = self.partial_conv(x[:, : self.conv_channels, :, :])
            return x

        x_conv, x_identity = torch.split(x, [self.conv_channels, self.identity_channels], dim=1)
        x_conv = self.partial_conv(x_conv)
        return torch.cat((x_conv, x_identity), dim=1)


class CGLU(nn.Module):
    """
    Convolutional gated linear unit.

    It constructs a value branch and a spatially modulated gate branch:
    value * SiLU(DWConv(gate)), followed by an output projection.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.value_proj = nn.Conv2d(channels, channels, kernel_size=1, stride=1, padding=0, bias=True)
        self.gate_proj = nn.Conv2d(channels, channels, kernel_size=1, stride=1, padding=0, bias=True)
        self.gate_dwconv = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, groups=channels, bias=True)
        self.act = nn.SiLU()
        self.out_proj = nn.Conv2d(channels, channels, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        value = self.value_proj(x)
        gate = self.act(self.gate_dwconv(self.gate_proj(x)))
        return self.out_proj(value * gate)


class FasterCGLU(nn.Module):
    """
    Faster-CGLU block.

    The block combines partial convolution, CGLU, DropPath, and residual learning.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n_div: int = 4,
        drop_path: float = 0.1,
        layer_scale_init_value: float = 0.0,
        pconv_forward_type: str = "split_cat",
    ):
        super().__init__()
        self.adjust_channel = Conv(c1, c2, 1) if c1 != c2 else None
        self.spatial_mixing = PartialConv3(c2, n_div=n_div, forward_type=pconv_forward_type)
        self.cglu = CGLU(c2)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        if layer_scale_init_value > 0:
            self.layer_scale = nn.Parameter(layer_scale_init_value * torch.ones((c2)), requires_grad=True)
        else:
            self.layer_scale = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.adjust_channel is not None:
            x = self.adjust_channel(x)

        shortcut = x
        x = self.spatial_mixing(x)
        x = self.cglu(x)

        if self.layer_scale is not None:
            x = self.layer_scale.unsqueeze(-1).unsqueeze(-1) * x

        return shortcut + self.drop_path(x)


class GCDA(nn.Module):
    """
    Gated Context-guided Defect Attention.

    GCDA follows a MANet-style multi-branch aggregation structure. The original
    bottleneck transformations are replaced with Faster-CGLU blocks.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        shortcut: bool = False,
        p: float = 1.0,
        kernel_size: int = 3,
        g: int = 1,
        e: float = 0.5,
    ):
        super().__init__()
        self.c = int(c2 * e)

        self.cv_first = Conv(c1, 2 * self.c, 1, 1)
        self.cv_final = Conv((4 + n) * self.c, c2, 1)

        self.cv_block_1 = Conv(2 * self.c, self.c, 1, 1)
        hidden_channels = int(p * 2 * self.c)
        self.cv_block_2 = nn.Sequential(
            Conv(2 * self.c, hidden_channels, 1, 1),
            DWConv(hidden_channels, hidden_channels, kernel_size, 1),
            Conv(hidden_channels, self.c, 1, 1),
        )

        self.m = nn.ModuleList(FasterCGLU(self.c, self.c) for _ in range(n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv_first(x)

        y0 = self.cv_block_1(y)
        y1 = self.cv_block_2(y)
        y2, y3 = y.chunk(2, dim=1)

        outputs = [y0, y1, y2, y3]
        outputs.extend(block(outputs[-1]) for block in self.m)

        return self.cv_final(torch.cat(outputs, dim=1))


__all__ = ["DropPath", "PartialConv3", "CGLU", "FasterCGLU", "GCDA"]
