"""Load a CPU checkpoint and render one trained class on a webcam frame."""

from pathlib import Path

import numpy as np
import torch

from .camvid import CLASS_NAMES, INPUT_SIZE
from .overlay import blend_mask, letterbox_rgb, restore_mask
from .unet import image_tensor, load_checkpoint


class Segmenter:
    def __init__(self, checkpoint: Path, class_name: str):
        self.class_id = CLASS_NAMES.index(class_name)
        self.class_name = class_name
        self.model = load_checkpoint(checkpoint)
        if getattr(self.model, "upsampling", None) == "upa":
            raise ValueError("This checkpoint uses official Upsample Anything. Evaluate it in the Colab T4 notebook.")

    @torch.inference_mode()
    def __call__(self, frame: np.ndarray) -> np.ndarray:
        rgb, content = letterbox_rgb(frame, INPUT_SIZE)
        logits = self.model(image_tensor(rgb).unsqueeze(0))
        mask = (logits[0].argmax(dim=0) == self.class_id).to(torch.uint8).numpy()
        restored = restore_mask(mask, content, (frame.shape[1], frame.shape[0]))
        return blend_mask(frame, restored)
