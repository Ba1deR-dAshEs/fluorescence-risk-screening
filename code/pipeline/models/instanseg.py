#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
InstanSeg-style segmentation adapter for comp_scope.

This is NOT the official InstanSeg implementation.

Design goal:
    Keep the existing project interface:
        forward(image) -> {"logits": logits}

    while borrowing the InstanSeg idea:
        - semantic foreground mask branch
        - pixel embedding branch for instance grouping
        - center/objectness branch
        - embedding/center-guided mask refinement

Existing training / dump / analyze code can ignore auxiliary outputs and use:
    output["logits"]

Auxiliary outputs:
    output["embedding"]      # [B, E, H, W]
    output["center_logits"]  # [B, 1, H, W]
    output["center_prob"]    # sigmoid(center_logits)
    output["cellprob"]       # sigmoid(logits)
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


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            _norm(out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            _norm(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            _norm(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            _norm(channels),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class EmbeddingGuidanceHead(nn.Module):
    """
    InstanSeg-inspired output head.

    It predicts:
        - foreground mask logits
        - pixel embeddings
        - center/objectness logits

    The embedding magnitude and center probability are used as gates to refine
    final mask logits. This keeps the current binary-mask training compatible
    while injecting an instance-embedding inductive bias.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 1,
        embedding_dim: int = 8,
    ):
        super().__init__()

        self.embedding_head = nn.Sequential(
            ResidualBlock(in_channels),
            nn.Conv2d(in_channels, embedding_dim, kernel_size=1),
        )

        self.center_head = nn.Sequential(
            ResidualBlock(in_channels),
            nn.Conv2d(in_channels, 1, kernel_size=1),
        )

        self.mask_pre_head = nn.Sequential(
            ResidualBlock(in_channels),
            nn.Conv2d(in_channels, out_channels, kernel_size=1),
        )

        self.embedding_gate = nn.Sequential(
            nn.Conv2d(embedding_dim + 1, in_channels, kernel_size=3, padding=1, bias=False),
            _norm(in_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False),
            _norm(in_channels),
            nn.Sigmoid(),
        )

        self.refine_head = nn.Sequential(
            ConvBlock(in_channels + out_channels + 1, in_channels),
            ResidualBlock(in_channels),
            nn.Conv2d(in_channels, out_channels, kernel_size=1),
        )

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        embedding = self.embedding_head(features)
        embedding = F.normalize(embedding, p=2, dim=1, eps=1e-6)

        center_logits = self.center_head(features)
        center_prob = torch.sigmoid(center_logits)

        coarse_logits = self.mask_pre_head(features)

        # Embedding magnitude is constant after L2 norm in theory, but local
        # numerical variation plus center_prob gives a stable, differentiable
        # instance-aware gate.
        embedding_strength = torch.sqrt(torch.sum(embedding * embedding, dim=1, keepdim=True) + 1e-8)
        gate_input = torch.cat([embedding, center_prob], dim=1)
        emb_gate = self.embedding_gate(gate_input)

        guided_features = features * (1.0 + emb_gate)
        refine_input = torch.cat([guided_features, coarse_logits, center_prob], dim=1)
        refined_logits = self.refine_head(refine_input)

        logits = coarse_logits + refined_logits

        return {
            "logits": logits,
            "embedding": embedding,
            "embedding_strength": embedding_strength,
            "center_logits": center_logits,
            "center_prob": center_prob,
            "cellprob": torch.sigmoid(logits),
        }


class InstanSegBackbone(nn.Module):
    """
    U-Net-like encoder-decoder with InstanSeg-style embedding output head.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 32,
        depth: int = 4,
        embedding_dim: int = 8,
    ):
        super().__init__()
        self.pool = nn.MaxPool2d(2, 2)

        self.encoders = nn.ModuleList()
        self.channels = []

        ch = in_channels
        for i in range(depth):
            out_ch = base_channels * (2 ** i)
            self.encoders.append(
                nn.Sequential(
                    ConvBlock(ch, out_ch),
                    ResidualBlock(out_ch),
                )
            )
            self.channels.append(out_ch)
            ch = out_ch

        bottleneck_ch = ch * 2
        self.bottleneck = nn.Sequential(
            ConvBlock(ch, bottleneck_ch),
            ResidualBlock(bottleneck_ch),
            ResidualBlock(bottleneck_ch),
        )

        decoder_ch = bottleneck_ch
        self.decoders = nn.ModuleList()
        for skip_ch in reversed(self.channels):
            self.decoders.append(
                nn.ModuleDict(
                    {
                        "up": nn.ConvTranspose2d(decoder_ch, skip_ch, kernel_size=2, stride=2),
                        "skip_gate": nn.Sequential(
                            nn.Conv2d(skip_ch, skip_ch, kernel_size=1, bias=False),
                            _norm(skip_ch),
                            nn.Sigmoid(),
                        ),
                        "conv": ConvBlock(skip_ch * 2, skip_ch),
                        "res": ResidualBlock(skip_ch),
                    }
                )
            )
            decoder_ch = skip_ch

        self.head = EmbeddingGuidanceHead(
            in_channels=decoder_ch,
            out_channels=out_channels,
            embedding_dim=embedding_dim,
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        input_size = x.shape[-2:]
        skips = []

        for enc in self.encoders:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)

        for dec, skip in zip(self.decoders, reversed(skips)):
            x = dec["up"](x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)

            skip = skip * dec["skip_gate"](skip)
            x = torch.cat([x, skip], dim=1)
            x = dec["conv"](x)
            x = dec["res"](x)

        out = self.head(x)

        if out["logits"].shape[-2:] != input_size:
            for key in ("logits", "center_logits", "center_prob", "cellprob", "embedding_strength"):
                out[key] = F.interpolate(
                    out[key],
                    size=input_size,
                    mode="bilinear",
                    align_corners=False,
                )
            out["embedding"] = F.interpolate(
                out["embedding"],
                size=input_size,
                mode="bilinear",
                align_corners=False,
            )
            out["embedding"] = F.normalize(out["embedding"], p=2, dim=1, eps=1e-6)
            out["cellprob"] = torch.sigmoid(out["logits"])
            out["center_prob"] = torch.sigmoid(out["center_logits"])

        return out


class InstanSegAdapter(nn.Module):
    """
    Pipeline-compatible InstanSeg-style adapter.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 32,
        depth: int = 4,
        embedding_dim: int = 8,
        **kwargs,
    ) -> None:
        super().__init__()
        self.backbone = InstanSegBackbone(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            depth=depth,
            embedding_dim=embedding_dim,
        )

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.backbone(image)
