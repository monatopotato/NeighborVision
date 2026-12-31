"""Distance-map loss terms for labeled CamVid contours."""

from math import hypot

import cv2
import numpy as np
import torch

from .camvid import IGNORE_ID


BORDER_MODES = ("off", "boundary", "hausdorff")


def distance_to_boundary(mask: np.ndarray, valid: np.ndarray) -> np.ndarray | None:
    """Approximate distances to class transitions between two labeled pixels."""
    boundary = np.zeros_like(mask)
    horizontal = (mask[:, 1:] != mask[:, :-1]) & valid[:, 1:] & valid[:, :-1]
    vertical = (mask[1:, :] != mask[:-1, :]) & valid[1:, :] & valid[:-1, :]
    boundary[:, :-1] |= horizontal
    boundary[:, 1:] |= horizontal
    boundary[:-1, :] |= vertical
    boundary[1:, :] |= vertical
    if not boundary.any():
        return None

    distance = cv2.distanceTransform((~boundary).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_5)
    return (distance + 0.5) / hypot(*mask.shape)


def border_loss(logits: torch.Tensor, labels: torch.Tensor, mode: str) -> torch.Tensor:
    """Compute a signed-distance boundary loss or a Hausdorff-style surrogate."""
    probabilities = logits.float().softmax(dim=1)[:, 1:]
    targets_cpu = labels.detach().cpu().numpy()
    predictions = logits.detach().argmax(dim=1).cpu().numpy() if mode == "hausdorff" else None
    distance_weights = np.zeros(probabilities.shape, dtype=np.float32)
    for frame, target in enumerate(targets_cpu):
        valid = target != IGNORE_ID
        for class_id in range(1, logits.shape[1]):
            foreground = target == class_id
            distance = distance_to_boundary(foreground, valid)
            if distance is None:
                continue
            if predictions is None:
                distance = np.where(foreground, -distance, distance)
            else:
                predicted = distance_to_boundary(predictions[frame] == class_id, valid)
                distance = distance ** 2
                if predicted is not None:
                    distance += predicted ** 2
            distance_weights[frame, class_id - 1] = distance * valid

    weights = torch.from_numpy(distance_weights).to(logits.device)
    classes = torch.arange(1, logits.shape[1], device=logits.device).view(1, -1, 1, 1)
    targets = labels.to(logits.device).unsqueeze(1) == classes
    difference = probabilities - targets.float()
    if predictions is not None:
        difference = difference.square()
    return (difference * weights).sum() / weights.count_nonzero().clamp_min(1)
