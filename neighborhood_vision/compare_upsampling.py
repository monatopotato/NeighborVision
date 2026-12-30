"""Compare a guided upsampler and bilinear interpolation on the same predictions."""

from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .camvid import CLASS_NAMES, IGNORE_ID, contact_row
from .train_unet import pixel_confusion, pixel_error_counts, summarize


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

        # The upstream implementation optimizes its own parameters using the RGB guide.
        started = perf_counter()
        with torch.enable_grad():
            guided = guided_upsample(rgb, probabilities)
        synchronize()
        seconds["upsample_anything"] += perf_counter() - started
        if guided.shape != bilinear.shape or not torch.isfinite(guided).all():
            raise RuntimeError("Upsample Anything returned invalid probabilities for a validation frame")

        predictions = (full_prediction, bilinear.argmax(dim=1)[0].cpu(), guided.argmax(dim=1)[0].cpu())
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
