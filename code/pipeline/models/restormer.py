#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Restormer-style denoising adapter for comp_scope.

This is NOT the official Restormer implementation.

Model name recommended:
    restormer

Goal:
    Borrow core Restormer ideas while keeping the current framework interface:
        forward(image) -> {"logits": denoised_image}

Core ideas:
    - restoration-specific transformer blocks
    - MDTA-style channel attention instead of expensive spatial global attention
    - gated depthwise-conv feed-forward network
    - U-shaped encoder-decoder for high-resolution image restoration
    - residual denoising: clean_pred = noisy_input + residual

MPS-safe:
    - no nn.MultiheadAttention
    - no large HW x HW attention
    - no inplace activation
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def _norm(channels: int) -> nn.Module:
    groups = min(8, channels)
    while groups > 1 and channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class BiasFreeLayerNorm2d(nn.Module):
    """
    Simple 2D LayerNorm-like normalization over channel dimension.
    MPS-safe and restoration-friendly.
    """

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.var(dim=1, keepdim=True, unbiased=False)
        return x / torch.sqrt(var + self.eps) * self.weight


class MDTA(nn.Module):
    """
    Restormer-style Multi-DConv Head Transposed Attention.

    This approximates Restormer's channel-attention idea:
        - q/k/v from 1x1 conv
        - depthwise conv injects local spatial context
        - attention is computed over channel dimension, not HW x HW space

    Input/output:
        [B, C, H, W]
    """

    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        assert channels % num_heads == 0, f"channels={channels} must be divisible by num_heads={num_heads}"

        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads

        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1, bias=False)
        self.qkv_dwconv = nn.Conv2d(
            channels * 3,
            channels * 3,
            kernel_size=3,
            padding=1,
            groups=channels * 3,
            bias=False,
        )
        self.project_out = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape

        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        # [B, heads, head_dim, HW]
        q = q.reshape(b, self.num_heads, self.head_dim, h * w)
        k = k.reshape(b, self.num_heads, self.head_dim, h * w)
        v = v.reshape(b, self.num_heads, self.head_dim, h * w)

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        # Channel attention: [B, heads, head_dim, head_dim]
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.temperature
        attn = F.softmax(attn, dim=-1)

        out = torch.matmul(attn, v)
        out = out.reshape(b, c, h, w)
        out = self.project_out(out)
        return out


class GDFN(nn.Module):
    """
    Restormer-style Gated-Dconv Feed-Forward Network.
    """

    def __init__(self, channels: int, expansion: float = 2.0):
        super().__init__()
        hidden = int(channels * expansion)
        self.project_in = nn.Conv2d(channels, hidden * 2, kernel_size=1, bias=False)
        self.dwconv = nn.Conv2d(
            hidden * 2,
            hidden * 2,
            kernel_size=3,
            padding=1,
            groups=hidden * 2,
            bias=False,
        )
        self.project_out = nn.Conv2d(hidden, channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.dwconv(self.project_in(x)).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x


class RestormerBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        num_heads: int = 4,
        ffn_expansion: float = 2.0,
    ):
        super().__init__()
        self.norm1 = BiasFreeLayerNorm2d(channels)
        self.attn = MDTA(channels, num_heads=num_heads)
        self.norm2 = BiasFreeLayerNorm2d(channels)
        self.ffn = GDFN(channels, expansion=ffn_expansion)

        self.scale1 = nn.Parameter(torch.tensor(0.1))
        self.scale2 = nn.Parameter(torch.tensor(0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.scale1 * self.attn(self.norm1(x))
        x = x + self.scale2 * self.ffn(self.norm2(x))
        return x


class Downsample(nn.Module):
    """
    Restormer uses pixel-unshuffle style downsampling.
    This implementation uses conv stride 2 for compatibility/stability.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels * 2, kernel_size=3, stride=2, padding=1, bias=False),
            _norm(channels * 2),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Upsample(nn.Module):
    """
    Restormer uses pixel-shuffle style upsampling.
    ConvTranspose2d keeps this adapter simple and framework-compatible.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(channels, channels // 2, kernel_size=2, stride=2, bias=False),
            _norm(channels // 2),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Restormer(nn.Module):
    """
    Framework-compatible Restormer-style denoising model.

    Input:
        image: [B, C, H, W]

    Output:
        {"logits": denoised_image}
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 32,
        depth: int = 4,
        blocks_per_stage: int = 2,
        num_heads: int = 4,
        ffn_expansion: float = 2.0,
        **kwargs,
    ) -> None:
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels

        # make base_channels divisible by num_heads
        if base_channels % num_heads != 0:
            base_channels = ((base_channels + num_heads - 1) // num_heads) * num_heads

        self.input_proj = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1, bias=False)

        self.encoder_blocks = nn.ModuleList()
        self.downs = nn.ModuleList()

        channels = base_channels
        encoder_channels = []
        for _ in range(depth):
            self.encoder_blocks.append(
                nn.Sequential(
                    *[
                        RestormerBlock(
                            channels,
                            num_heads=num_heads,
                            ffn_expansion=ffn_expansion,
                        )
                        for _ in range(blocks_per_stage)
                    ]
                )
            )
            encoder_channels.append(channels)
            self.downs.append(Downsample(channels))
            channels *= 2

        self.bottleneck = nn.Sequential(
            *[
                RestormerBlock(
                    channels,
                    num_heads=num_heads,
                    ffn_expansion=ffn_expansion,
                )
                for _ in range(blocks_per_stage + 1)
            ]
        )

        self.ups = nn.ModuleList()
        self.fuse = nn.ModuleList()
        self.decoder_blocks = nn.ModuleList()

        for skip_ch in reversed(encoder_channels):
            self.ups.append(Upsample(channels))
            channels //= 2

            self.fuse.append(nn.Conv2d(channels + skip_ch, channels, kernel_size=1, bias=False))
            self.decoder_blocks.append(
                nn.Sequential(
                    *[
                        RestormerBlock(
                            channels,
                            num_heads=num_heads,
                            ffn_expansion=ffn_expansion,
                        )
                        for _ in range(blocks_per_stage)
                    ]
                )
            )

        self.refine = nn.Sequential(
            RestormerBlock(base_channels, num_heads=num_heads, ffn_expansion=ffn_expansion),
            RestormerBlock(base_channels, num_heads=num_heads, ffn_expansion=ffn_expansion),
        )

        self.output_head = nn.Conv2d(base_channels, out_channels, kernel_size=3, padding=1)
        self.res_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        input_size = image.shape[-2:]

        x = self.input_proj(image)
        skips = []

        for block, down in zip(self.encoder_blocks, self.downs):
            x = block(x)
            skips.append(x)
            x = down(x)

        x = self.bottleneck(x)

        for up, fuse, block, skip in zip(
            self.ups,
            self.fuse,
            self.decoder_blocks,
            reversed(skips),
        ):
            x = up(x)

            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)

            x = torch.cat([x, skip], dim=1)
            x = fuse(x)
            x = block(x)

        x = self.refine(x)
        residual = self.output_head(x)

        if residual.shape[-2:] != input_size:
            residual = F.interpolate(residual, size=input_size, mode="bilinear", align_corners=False)

        if self.out_channels == image.shape[1]:
            logits = image + self.res_scale * residual
        else:
            logits = self.res_scale * residual

        return {
            "logits": logits,
            "residual": residual,
        }


# Optional alias if model_factory prefers Adapter naming.
RestormerAdapter = Restormer
