"""Frame and mask geometry independent of capture and display."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    width: int
    height: int

    @property
    def region(self) -> tuple[slice, slice]:
        return slice(self.y, self.y + self.height), slice(self.x, self.x + self.width)


def fit_rect(width: int, height: int, target_width: int, target_height: int) -> Rect:
    """Return the centered content rectangle after an aspect-preserving resize."""
    scale = min(target_width / width, target_height / height)
    scaled_width = max(1, round(width * scale))
    scaled_height = max(1, round(height * scale))
    return Rect(
        (target_width - scaled_width) // 2,
        (target_height - scaled_height) // 2,
        scaled_width,
        scaled_height,
    )


def letterbox_rgb(frame: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, Rect]:
    """Turn an OpenCV BGR frame into a padded RGB image for training or inference."""
    width, height = size
    content = fit_rect(frame.shape[1], frame.shape[0], width, height)
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    rgb[content.region] = cv2.resize(
        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (content.width, content.height),
    )
    return rgb, content


def restore_mask(mask: np.ndarray, content: Rect, frame_size: tuple[int, int]) -> np.ndarray:
    """Crop model-input padding from a uint8 mask and restore the frame size."""
    return cv2.resize(mask[content.region], frame_size, interpolation=cv2.INTER_NEAREST)


def blend_mask(
    frame: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int] = (70, 230, 100),
    opacity: float = 0.45,
) -> np.ndarray:
    """Tint nonzero pixels in a frame-sized mask. Color and frame use BGR order."""
    if mask.shape != frame.shape[:2]:
        raise ValueError("Mask must match the frame height and width")
    selected = mask != 0
    result = frame.copy()
    result[selected] = np.rint((1 - opacity) * frame[selected] + opacity * np.array(color))
    return result


def blend_classes(
    frame: np.ndarray, classes: np.ndarray, palette: np.ndarray, class_id: int | None = None,
    opacity: float = 0.45,
) -> np.ndarray:
    """Tint known classes with their BGR colors, leaving background untouched in all-class mode."""
    if classes.shape != frame.shape[:2]:
        raise ValueError("Class map must match the frame height and width")
    selected = (classes > 0) & (classes < len(palette)) if class_id is None else classes == class_id
    result = frame.copy()
    result[selected] = np.rint(
        (1 - opacity) * frame[selected] + opacity * palette[classes[selected]],
    )
    return result


def preview_frame(frame: np.ndarray) -> np.ndarray:
    """Exercise the same geometry a future model mask will use."""
    model_width, model_height = 256, 192
    height, width = frame.shape[:2]
    content = fit_rect(width, height, model_width, model_height)
    mask = np.zeros((model_height, model_width), dtype=np.uint8)
    cv2.ellipse(
        mask,
        (content.x + content.width // 2, content.y + content.height // 2),
        (content.width // 4, content.height // 4),
        angle=0,
        startAngle=0,
        endAngle=360,
        color=1,
        thickness=-1,
    )
    return blend_mask(frame, restore_mask(mask, content, (width, height)))
