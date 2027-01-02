"""Preprocessing and portable checkpoint helpers for the editable U-Net."""

from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import torch

from . import unet_model
from .camvid import CLASS_NAMES, INPUT_SIZE
from .unet_model import UNet


PREPROCESSING = "letterbox-rgb-zero-pad-divide-by-255"


def model_source_digest(model_definition=None) -> str:
    model_definition = unet_model if model_definition is None else model_definition
    source = Path(model_definition.__file__).read_text(encoding="utf-8")
    return sha256(source.rstrip().encode("utf-8")).hexdigest()


def image_tensor(rgb: np.ndarray) -> torch.Tensor:
    """Convert an HWC uint8 RGB image to the CHW float32 training contract."""
    return torch.from_numpy(rgb).permute(2, 0, 1).contiguous().float().div_(255)


def save_checkpoint(path: Path, model: UNet, epoch: int, val_miou: float) -> None:
    checkpoint = {
        "architecture": unet_model.ARCHITECTURE,
        "model_source_digest": model_source_digest(),
        "preprocessing": PREPROCESSING,
        "base_channels": model.base_channels,
        "classes": list(CLASS_NAMES),
        "input_size": list(INPUT_SIZE),
        "epoch": epoch,
        "val_miou": val_miou,
        "state_dict": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
    }
    if hasattr(model, "upsampling"):
        checkpoint["upsampling"] = model.upsampling
    if getattr(model, "upsampling", None) == "upa" and hasattr(model, "upa_stride"):
        checkpoint["upa_stride"] = model.upa_stride
    if hasattr(model, "bottleneck_blocks"):
        checkpoint["bottleneck_blocks"] = model.bottleneck_blocks
    if getattr(model, "upa_skip_connections", False):
        checkpoint["upa_skip_connections"] = True
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, partial)
    partial.replace(path)


def load_checkpoint(path: Path, device: torch.device | str = "cpu", *, model_definition=None) -> UNet:
    model_definition = unet_model if model_definition is None else model_definition
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or (
        checkpoint.get("architecture") != model_definition.ARCHITECTURE
        or checkpoint.get("preprocessing") != PREPROCESSING
        or checkpoint.get("classes") != list(CLASS_NAMES)
        or checkpoint.get("input_size") != list(INPUT_SIZE)
    ):
        raise ValueError("This checkpoint does not match this U-Net or its CamVid preprocessing")
    if "model_source_digest" in checkpoint and checkpoint["model_source_digest"] != model_source_digest(model_definition):
        raise ValueError("Use the unet_model.py exported with this checkpoint in neighborhood_vision/")
    options = {"base_channels": checkpoint["base_channels"]}
    for name in ("upsampling", "upa_stride", "bottleneck_blocks", "upa_skip_connections"):
        if name in checkpoint:
            options[name] = checkpoint[name]
    model = model_definition.UNet(**options)
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()


def load_checkpoint_with_source(path: Path, source: Path, device: torch.device | str = "cpu") -> UNet:
    """Load a checkpoint alongside its exported architecture definition."""
    spec = spec_from_file_location("neighborhood_vision.exported_unet_model", source)
    model_definition = module_from_spec(spec)
    spec.loader.exec_module(model_definition)
    return load_checkpoint(path, device, model_definition=model_definition)
