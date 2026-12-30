"""A small U-Net with two encoder levels and independently editable layers."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from .camvid import CLASS_NAMES, INPUT_SIZE


ARCHITECTURE = "small-unet-v1"
PREPROCESSING = "letterbox-rgb-zero-pad-divide-by-255"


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


def image_tensor(rgb: np.ndarray) -> torch.Tensor:
    """Convert an HWC uint8 RGB image to the CHW float32 training contract."""
    return torch.from_numpy(rgb).permute(2, 0, 1).contiguous().float().div_(255)


def save_checkpoint(path: Path, model: UNet, epoch: int, val_miou: float) -> None:
    checkpoint = {
        "architecture": ARCHITECTURE,
        "preprocessing": PREPROCESSING,
        "base_channels": model.base_channels,
        "classes": list(CLASS_NAMES),
        "input_size": list(INPUT_SIZE),
        "epoch": epoch,
        "val_miou": val_miou,
        "state_dict": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, partial)
    partial.replace(path)


def load_checkpoint(path: Path, device: torch.device | str = "cpu") -> UNet:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or (
        checkpoint.get("architecture") != ARCHITECTURE
        or checkpoint.get("preprocessing") != PREPROCESSING
        or checkpoint.get("classes") != list(CLASS_NAMES)
        or checkpoint.get("input_size") != list(INPUT_SIZE)
    ):
        raise ValueError("This checkpoint does not match this U-Net or its CamVid preprocessing")
    model = UNet(base_channels=checkpoint["base_channels"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()
