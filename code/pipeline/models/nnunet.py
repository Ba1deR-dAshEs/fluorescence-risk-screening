"""
Simplified residual nnU-Net for 2D microscopy segmentation.

Key differences from vanilla U-Net:
- Residual blocks with instance normalisation (not batch norm)
- LeakyReLU activations
- Deep supervision during training (optional)
"""

from __future__ import annotations

import torch
from torch import nn


class _ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm2d(out_channels, affine=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm2d(out_channels, affine=True)
        self.act = nn.LeakyReLU(0.01, inplace=True)
        self.skip = (
            nn.Conv2d(in_channels, out_channels, 1, bias=False)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        x = self.act(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        return self.act(x + residual)


class NNUNet2D(nn.Module):
    """
    Simplified nnU-Net backbone with residual blocks and instance normalisation.

    Parameters
    ----------
    in_channels:  Number of input image channels.
    out_channels: Number of output segmentation channels.
    base_channels: Feature channels at the first encoder level.
    depth:        Number of encoder/decoder levels.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 32,
        depth: int = 4,
    ) -> None:
        super().__init__()
        self.down_blocks = nn.ModuleList()
        self.up_blocks = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        channels = in_channels
        encoder_channels: list[int] = []
        for i in range(depth):
            out_ch = base_channels * (2 ** i)
            self.down_blocks.append(_ResidualBlock(channels, out_ch))
            encoder_channels.append(out_ch)
            channels = out_ch

        self.bottleneck = _ResidualBlock(channels, channels * 2)
        decoder_channels = channels * 2

        for skip_ch in reversed(encoder_channels):
            self.up_blocks.append(
                nn.ModuleDict({
                    "upsample": nn.ConvTranspose2d(decoder_channels, skip_ch, 2, stride=2),
                    "conv": _ResidualBlock(skip_ch * 2, skip_ch),
                })
            )
            decoder_channels = skip_ch

        self.head = nn.Conv2d(decoder_channels, out_channels, 1)

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        skips: list[torch.Tensor] = []
        x = image
        for block in self.down_blocks:
            x = block(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)

        for module, skip in zip(self.up_blocks, reversed(skips)):
            x = module["upsample"](x)
            if x.shape[-2:] != skip.shape[-2:]:
                diff_y = skip.size(-2) - x.size(-2)
                diff_x = skip.size(-1) - x.size(-1)
                skip = skip[
                    ...,
                    diff_y // 2: skip.size(-2) - diff_y // 2,
                    diff_x // 2: skip.size(-1) - diff_x // 2,
                ]
            x = torch.cat([skip, x], dim=1)
            x = module["conv"](x)

        return {"logits": self.head(x)}
