"""
Compact U-Net architecture for 2D microscopy tasks.
"""

from __future__ import annotations

import torch
from torch import nn


def _conv_block(in_channels: int, out_channels: int, activation: nn.Module) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        activation,
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        activation,
    )


class UNet2D(nn.Module):
    """Simple yet flexible U-Net backbone."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 32,
        depth: int = 4,
        activation: nn.Module | None = None,
    ) -> None:
        super().__init__()
        activation = activation or nn.ReLU(inplace=True)

        self.down_blocks = nn.ModuleList()
        self.up_blocks = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        channels = in_channels
        encoder_channels = []
        for scale in range(depth):
            out_ch = base_channels * (2**scale)
            self.down_blocks.append(_conv_block(channels, out_ch, activation))
            encoder_channels.append(out_ch)
            channels = out_ch

        self.bottleneck = _conv_block(channels, channels * 2, activation)
        decoder_channels = channels * 2

        for skip_channels in reversed(encoder_channels):
            self.up_blocks.append(
                nn.ModuleDict(
                    {
                        "upsample": nn.ConvTranspose2d(decoder_channels, skip_channels, kernel_size=2, stride=2),
                        "conv": _conv_block(skip_channels * 2, skip_channels, activation),
                    }
                )
            )
            decoder_channels = skip_channels

        self.head = nn.Conv2d(decoder_channels, out_channels, kernel_size=1)

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        skips = []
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
                    diff_y // 2 : skip.size(-2) - diff_y // 2,
                    diff_x // 2 : skip.size(-1) - diff_x // 2,
                ]
            x = torch.cat([skip, x], dim=1)
            x = module["conv"](x)

        logits = self.head(x)
        return {"logits": logits}
