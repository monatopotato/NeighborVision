"""Editable U-Net layers shared by the notebook and desktop preview."""

import torch
from torch import nn

from .camvid import CLASS_NAMES


ARCHITECTURE = "small-unet-v1"


def double_conv(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
    )


class UNet(nn.Module):
    def __init__(self, base_channels: int = 16):
        super().__init__()
        if base_channels < 1:
            raise ValueError("base_channels must be positive")
        self.base_channels = base_channels
        c = base_channels
        self.encoder1 = double_conv(3, c)
        self.encoder2 = double_conv(c, 2 * c)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bottleneck = double_conv(2 * c, 4 * c)

        self.up2 = nn.ConvTranspose2d(4 * c, 2 * c, kernel_size=2, stride=2)
        self.decoder2 = double_conv(4 * c, 2 * c)
        self.up1 = nn.ConvTranspose2d(2 * c, c, kernel_size=2, stride=2)
        self.decoder1 = double_conv(2 * c, c)
        self.head = nn.Conv2d(c, len(CLASS_NAMES), kernel_size=1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        skip1 = self.encoder1(image)
        skip2 = self.encoder2(self.pool(skip1))
        center = self.bottleneck(self.pool(skip2))

        decoded2 = self.decoder2(torch.cat((self.up2(center), skip2), dim=1))
        decoded1 = self.decoder1(torch.cat((self.up1(decoded2), skip1), dim=1))
        return self.head(decoded1)
