"""Compare a guided upsampler and bilinear interpolation on the same predictions."""

from pathlib import Path
from runpy import run_path
from time import perf_counter
from urllib.request import urlretrieve

import numpy as np
import torch
from torch.nn import functional as F

from .camvid import CLASS_NAMES, IGNORE_ID, contact_row
from .train_unet import pixel_confusion, pixel_error_counts, summarize


UPA_REVISION = "39251463a8bb352785c063c3c3f941f1dcdf4c51"


def load_official_upa(directory: Path):
    upstream = directory / f"upsample_anything_{UPA_REVISION}.py"
    if not upstream.exists():
        partial = upstream.with_suffix(".py.part")
        url = f"https://raw.githubusercontent.com/seominseok0429/Upsample-Anything_Pytorch/{UPA_REVISION}/src/upsample_anything.py"
        urlretrieve(url, partial)
        partial.replace(upstream)
    return run_path(str(upstream))["UPA"]


def upa_prediction(rgb: np.ndarray, probabilities: torch.Tensor, upsample) -> torch.Tensor:
    height, width = rgb.shape[:2]
    low_height, low_width = probabilities.shape[-2:]
    scale, remainder = divmod(height, low_height)
    if scale < 2 or remainder or scale * low_width != width:
        raise ValueError("UPA requires the RGB guide to be an integer multiple of the score map on both axes")
    # The official operator optimizes a separate kernel while the U-Net weights stay frozen.
    with torch.enable_grad():
        output = upsample(rgb, probabilities)
    if output.shape != (*probabilities.shape[:2], height, width) or not torch.isfinite(output).all():
        raise RuntimeError("Upsample Anything returned invalid probabilities")
    return output.argmax(dim=1)[0].cpu()


def evaluate_upa(model, examples, device, upsample) -> tuple[torch.Tensor, np.ndarray]:
    """Score an encoder-only checkpoint using official UPA as the sole upsampler."""
    model.eval()
    count = len(CLASS_NAMES)
    confusion = torch.zeros((count, count), dtype=torch.int64)
    sample = None
    for image, labels in examples:
        rgb = (image.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        with torch.no_grad():
            probabilities = model(image.unsqueeze(0).to(device)).softmax(dim=1)
        prediction = upa_prediction(rgb, probabilities, upsample)
        confusion += pixel_confusion(prediction, labels)
        if sample is None:
            masked = prediction.masked_fill(labels == IGNORE_ID, IGNORE_ID)
            sample = np.vstack([
                contact_row(rgb, labels.numpy(), "Ground truth"),
                contact_row(rgb, masked.numpy(), "Official UPA only"),
            ])
    if sample is None:
        raise ValueError("Select at least one frame")
    return confusion, sample


def compare_upsampling(model, examples, device, guided_upsample) -> tuple[dict, np.ndarray]:
    model.eval()
    names = ("full_resolution", "bilinear", "upsample_anything")
    count = len(CLASS_NAMES)
    matrices = {name: torch.zeros((count, count), dtype=torch.int64) for name in names}
    seconds = {name: 0.0 for name in names[1:]}
    frames = 0

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for image, labels in examples:
        rgb = (image.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        height, width = labels.shape
        if height % 8 or width % 8:
            raise ValueError("The input must be divisible by 8 to run this U-Net at half resolution")
        full_image = image.unsqueeze(0).to(device)
        with torch.no_grad():
            full_prediction = model(full_image).argmax(dim=1)[0].cpu()
            half_image = F.interpolate(full_image, size=(height // 2, width // 2), mode="area")
            probabilities = model(half_image).softmax(dim=1)

        if probabilities.shape != (1, count, height // 2, width // 2):
            raise ValueError("The model must return six class channels at the half-size input resolution")

        synchronize()
        started = perf_counter()
        bilinear = F.interpolate(probabilities, size=(height, width), mode="bilinear", align_corners=False)
        synchronize()
        seconds["bilinear"] += perf_counter() - started

        started = perf_counter()
        guided_prediction = upa_prediction(rgb, probabilities, guided_upsample)
        synchronize()
        seconds["upsample_anything"] += perf_counter() - started

        predictions = (full_prediction, bilinear.argmax(dim=1)[0].cpu(), guided_prediction)
        for name, prediction in zip(names, predictions):
            matrices[name] += pixel_confusion(prediction, labels)

        if frames == 0:
            rows = [contact_row(rgb, labels.numpy(), "Ground truth")]
            for name, prediction in zip(names, predictions):
                mask = prediction.masked_fill(labels == IGNORE_ID, IGNORE_ID).numpy()
                rows.append(contact_row(rgb, mask, name.replace("_", " ")))
            sample = np.vstack(rows)
        frames += 1

    if not frames:
        raise ValueError("Select at least one validation frame")
    report = {"frames": frames, "methods": {}}
    for name, matrix in matrices.items():
        metrics = {**summarize(matrix), "pixel_errors": pixel_error_counts(matrix)}
        if name in seconds:
            metrics["upsample_ms_per_image"] = seconds[name] * 1000 / frames
        report["methods"][name] = metrics
    return report, sample
