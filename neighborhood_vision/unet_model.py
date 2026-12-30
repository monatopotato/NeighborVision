"""Editable U-Net layers shared by the notebook and desktop preview."""

from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from .camvid import CLASS_NAMES


ARCHITECTURE = "small-unet-v1"


def double_conv(in_channels: int, out_channels: int, *, dilation: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=dilation, dilation=dilation, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=dilation, dilation=dilation, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
    )


class ResidualBlock(nn.Module):
    """Refine bottleneck features without changing their shape."""

    def __init__(self, channels: int, *, dilation: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return F.relu(features + self.layers(features))


class GuidedUp(nn.Module):
    """Use encoder features to learn a blend between two resize methods."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.project = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.gate = nn.Conv2d(out_channels, 1, kernel_size=3, padding=1)

    def forward(self, features: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        features = self.project(features)
        size = skip.shape[-2:]
        smooth = F.interpolate(features, size=size, mode="bilinear", align_corners=False)
        sharp = F.interpolate(features, size=size, mode="nearest")
        weight = torch.sigmoid(self.gate(skip))
        return smooth + weight * (sharp - smooth)


class UNet(nn.Module):
    def __init__(
        self, base_channels: int = 16, upsampling: str = "transpose", upa_stride: int = 4,
        bottleneck_blocks: int = 0,
    ):
        super().__init__()
        if base_channels < 1:
            raise ValueError("base_channels must be positive")
        if upsampling not in {"transpose", "guided", "upa"}:
            raise ValueError(f"Unknown U-Net upsampling method: {upsampling!r}")
        if upa_stride not in {2, 4}:
            raise ValueError("UPA score stride must be 2 or 4")
        if not isinstance(bottleneck_blocks, int) or bottleneck_blocks < 0:
            raise ValueError("The number of bottleneck blocks must be a nonnegative integer")
        self.base_channels = base_channels
        self.upsampling = upsampling
        self.upa_stride = upa_stride
        self.bottleneck_blocks = bottleneck_blocks
        c = base_channels
        self.encoder1 = double_conv(3, c)
        self.encoder2 = double_conv(c, 2 * c)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        dilation = 2 if upsampling == "upa" and upa_stride == 2 else 1
        self.bottleneck = double_conv(2 * c, 4 * c, dilation=dilation)
        self.bottleneck_residuals = nn.Sequential(*(
            ResidualBlock(4 * c, dilation=dilation) for _ in range(bottleneck_blocks)
        ))

        if upsampling == "upa":
            self.head = nn.Conv2d(4 * c, len(CLASS_NAMES), kernel_size=1)
            return

        make_up = GuidedUp if upsampling == "guided" else partial(nn.ConvTranspose2d, kernel_size=2, stride=2)
        self.up2 = make_up(4 * c, 2 * c)
        self.decoder2 = double_conv(4 * c, 2 * c)
        self.up1 = make_up(2 * c, c)
        self.decoder1 = double_conv(2 * c, c)
        self.head = nn.Conv2d(c, len(CLASS_NAMES), kernel_size=1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        skip1 = self.encoder1(image)
        skip2 = self.encoder2(self.pool(skip1))
        center_input = skip2 if self.upsampling == "upa" and self.upa_stride == 2 else self.pool(skip2)
        center = self.bottleneck_residuals(self.bottleneck(center_input))
        if self.upsampling == "upa":
            return self.head(center)

        up2 = self.up2(center, skip2) if self.upsampling == "guided" else self.up2(center)
        decoded2 = self.decoder2(torch.cat((up2, skip2), dim=1))
        up1 = self.up1(decoded2, skip1) if self.upsampling == "guided" else self.up1(decoded2)
        decoded1 = self.decoder1(torch.cat((up1, skip1), dim=1))
        return self.head(decoded1)
