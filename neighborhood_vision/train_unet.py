"""CamVid batches, training, and evaluation shared by Colab and local checks."""

import csv
from functools import partial
from math import isfinite
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, default_collate

from .border_losses import BORDER_MODES, border_loss
from .camvid import CLASS_NAMES, IGNORE_ID, read_pair
from .unet import UNet, image_tensor, save_checkpoint


class CamVidDataset(Dataset):
    def __init__(self, manifest: Path, images: Path, masks: Path, *, augment: bool = False):
        with manifest.open(encoding="utf-8", newline="") as handle:
            self.rows = list(csv.DictReader(handle))
        self.images = images
        self.masks = masks
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[index]
        flip = self.augment and bool(torch.rand(()) < 0.5)
        rgb, ids, _ = read_pair(self.images / row["image"], self.masks / row["mask"], flip=flip)
        return image_tensor(rgb), torch.from_numpy(ids).long()


def pad_eval_batch(samples, batch_size: int):
    """Preserve one batch shape for XLA and ignore all pixels in dummy samples."""
    image, target = samples[0]
    padding = (torch.zeros_like(image), torch.full_like(target, IGNORE_ID))
    return default_collate(samples + [padding] * (batch_size - len(samples)))


def make_loader(dataset: Dataset, batch_size: int, *, training: bool, workers: int = 0) -> DataLoader:
    if batch_size < 1 or len(dataset) < (batch_size if training else 1):
        raise ValueError("The dataset must contain at least one full training batch or one evaluation frame")
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=training, drop_last=training,
        num_workers=workers, persistent_workers=workers > 0,
        collate_fn=None if training else partial(pad_eval_batch, batch_size=batch_size),
    )


def get_device(backend: str):
    if backend == "tpu":
        import torch_xla
        import torch_xla.runtime as xr

        device = torch_xla.device()
        if xr.device_type() != "TPU":
            raise RuntimeError(f"Expected a TPU, but PJRT selected {xr.device_type()}")
        return device, torch_xla.sync
    if backend == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. In Colab, select Runtime → Change runtime type → T4 GPU.")
        return torch.device("cuda:0"), None
    if backend == "cpu":
        return torch.device("cpu"), None
    raise ValueError(f"Unknown device backend {backend!r}")


def match_target_size(target: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Sample integer class IDs at the score resolution, preserving the ignore ID."""
    if target.shape[-2:] == size:
        return target
    return F.interpolate(target.unsqueeze(1).float(), size=size, mode="nearest-exact").squeeze(1).long()


def soft_dice_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Average soft overlap loss over target classes present in the labeled batch."""
    class_ids = torch.arange(1, logits.shape[1], device=logits.device).view(1, -1, 1, 1)
    targets = labels.unsqueeze(1) == class_ids
    valid = labels.unsqueeze(1) != IGNORE_ID
    probabilities = logits.float().softmax(dim=1)[:, 1:] * valid
    axes = (0, 2, 3)
    intersection = (probabilities * targets).sum(dim=axes)
    target_area = targets.sum(dim=axes)
    denominator = probabilities.sum(dim=axes) + target_area
    dice = 2 * intersection / denominator.clamp_min(1e-6)
    present = target_area > 0
    return ((1 - dice) * present).sum() / present.sum().clamp_min(1)


def neighbor_consistency_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Penalize disagreement between adjacent pixels within the same labeled region."""
    probabilities = logits.float().softmax(dim=1)
    left, right = labels[..., :-1], labels[..., 1:]
    top, bottom = labels[:, :-1, :], labels[:, 1:, :]
    horizontal = (left == right) & (left != IGNORE_ID)
    vertical = (top == bottom) & (top != IGNORE_ID)
    horizontal_delta = (probabilities[..., 1:] - probabilities[..., :-1]).abs().sum(dim=1)
    vertical_delta = (probabilities[:, :, 1:, :] - probabilities[:, :, :-1, :]).abs().sum(dim=1)
    distance = (horizontal_delta * horizontal).sum() + (vertical_delta * vertical).sum()
    return 0.5 * distance / (horizontal.sum() + vertical.sum()).clamp_min(1)


def train_epoch(
    model, batches, optimizer, device, sync=None, *, class_weights=None, dice_weight=0.0, smoothness_weight=0.0,
    border_mode="off", border_weight=0.0,
) -> float:
    model.train()
    weights = class_weights.to(device) if class_weights is not None else None
    criterion = nn.CrossEntropyLoss(weight=weights, ignore_index=IGNORE_ID, reduction="sum")
    loss_total = torch.zeros((), device=device)
    weight_total = torch.zeros((), device=device)
    for images, labels in batches:
        images = images.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        target = match_target_size(labels, logits.shape[-2:])
        labels = target.to(device)
        valid = labels != IGNORE_ID
        if weights is None:
            normalizer = valid.sum()
        else:
            normalizer = (weights[labels.masked_fill(~valid, 0)] * valid).sum()
        loss_sum = criterion(logits, labels)
        loss = loss_sum / normalizer.clamp_min(1)
        if dice_weight:
            dice = dice_weight * soft_dice_loss(logits, labels)
            loss = loss + dice
            loss_sum = loss_sum + dice * normalizer
        if smoothness_weight:
            smoothness = smoothness_weight * neighbor_consistency_loss(logits, labels)
            loss = loss + smoothness
            loss_sum = loss_sum + smoothness * normalizer
        if border_mode != "off" and border_weight:
            border = border_weight * border_loss(logits, target, border_mode)
            loss = loss + border
            loss_sum = loss_sum + border * normalizer
        loss.backward()
        optimizer.step()
        loss_total += loss_sum.detach()
        weight_total += normalizer
        if sync is not None:
            sync()
    return (loss_total / weight_total.clamp_min(1)).item()


def pixel_confusion(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Rows are ground-truth classes and columns are predicted classes."""
    count = len(CLASS_NAMES)
    valid = target != IGNORE_ID
    pairs = count * target[valid] + prediction[valid]
    return torch.bincount(pairs, minlength=count * count).reshape(count, count)


@torch.no_grad()
def evaluate(model, batches, device) -> torch.Tensor:
    model.eval()
    count = len(CLASS_NAMES)
    confusion = torch.zeros((count, count), dtype=torch.int64)
    for images, target in batches:
        prediction = model(images.to(device)).argmax(dim=1).cpu()
        confusion += pixel_confusion(prediction, match_target_size(target, prediction.shape[-2:]))
    return confusion


def pixel_error_counts(confusion: torch.Tensor) -> dict:
    """Count errors overall and by ground-truth class, excluding ignored pixels."""
    true_counts = confusion.sum(dim=1).tolist()
    correct_counts = confusion.diag().tolist()

    def counts(total: int, correct: int) -> dict:
        wrong = total - correct
        return {
            "total_pixels": total,
            "correct_pixels": correct,
            "wrong_pixels": wrong,
            "error_rate": wrong / total if total else None,
        }

    return {
        **counts(sum(true_counts), sum(correct_counts)),
        "by_true_class": {
            name: counts(total, correct)
            for name, total, correct in zip(CLASS_NAMES, true_counts, correct_counts)
        },
    }


def summarize(confusion: torch.Tensor) -> dict:
    intersection = confusion.diag()
    union = confusion.sum(0) + confusion.sum(1) - intersection
    per_class = {
        name: float(intersection[index] / union[index]) if union[index] else None
        for index, name in enumerate(CLASS_NAMES)
    }
    targets = [per_class[name] for name in CLASS_NAMES[1:] if per_class[name] is not None]
    if not targets:
        raise ValueError("No target-class pixels were evaluated")
    return {"target_miou": sum(targets) / len(targets), "per_class_iou": per_class}


def training_pixel_counts(coverage: Path) -> dict[int, int]:
    with coverage.open(encoding="utf-8", newline="") as handle:
        return {
            int(row["class_id"]): int(row["pixels"])
            for row in csv.DictReader(handle) if row["split"] == "train" and int(row["class_id"]) != IGNORE_ID
        }


def balanced_class_weights(coverage: Path) -> torch.Tensor:
    """Give rare classes more influence using only the training pixel counts."""
    counts = training_pixel_counts(coverage)
    most_common = max(counts.values(), default=0)
    if most_common == 0:
        raise ValueError("The coverage report contains no labeled training pixels")
    weights = []
    for class_id in range(len(CLASS_NAMES)):
        count = counts.get(class_id, 0)
        weights.append(min(4.0, (most_common / count) ** 0.5) if count else 1.0)
    return torch.tensor(weights, dtype=torch.float32)


def majority_baseline(confusion: torch.Tensor, coverage: Path) -> dict:
    counts = training_pixel_counts(coverage)
    majority_id = max(counts, key=counts.__getitem__)
    baseline = torch.zeros_like(confusion)
    baseline[:, majority_id] = confusion.sum(dim=1)
    return {"class": CLASS_NAMES[majority_id], **summarize(baseline)}


def fit(
    model: UNet, train_batches: DataLoader, val_batches: DataLoader, checkpoint: Path,
    device: torch.device, *, epochs: int, learning_rate: float, sync=None, on_epoch_end=None, class_weights=None,
    dice_weight: float = 0.0, smoothness_weight: float = 0.0, border_mode: str = "off", border_weight: float = 0.0,
) -> list[dict]:
    if epochs < 1 or learning_rate <= 0:
        raise ValueError("Use at least one epoch and a positive learning rate")
    if not isfinite(dice_weight) or dice_weight < 0:
        raise ValueError("The Dice weight must be finite and nonnegative")
    if not isfinite(smoothness_weight) or smoothness_weight < 0:
        raise ValueError("The smoothness weight must be finite and nonnegative")
    if border_mode not in BORDER_MODES:
        raise ValueError(f"Unknown border loss {border_mode!r}")
    if not isfinite(border_weight) or border_weight < 0:
        raise ValueError("The border loss weight must be finite and nonnegative")
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    best_miou = -1.0
    history = []
    for epoch in range(1, epochs + 1):
        started = perf_counter()
        loss = train_epoch(model, train_batches, optimizer, device, sync,
                           class_weights=class_weights, dice_weight=dice_weight, smoothness_weight=smoothness_weight,
                           border_mode=border_mode, border_weight=border_weight)
        val = summarize(evaluate(model, val_batches, device))
        elapsed = perf_counter() - started
        history.append({"epoch": epoch, "loss": loss, "seconds": elapsed, "validation": val})
        miou = val["target_miou"]
        print(f"Epoch {epoch:02d} | loss {loss:.4f} | validation target mIoU {miou:.1%} | {elapsed:.1f}s", flush=True)
        if miou > best_miou:
            best_miou = miou
            save_checkpoint(checkpoint, model, epoch, miou)
        if on_epoch_end is not None:
            on_epoch_end(history)
    return history
