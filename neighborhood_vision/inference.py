"""Load a CPU checkpoint and render one trained class on a webcam frame."""

from functools import partial
from pathlib import Path
from threading import Event

import cv2
import numpy as np
import torch

from .camvid import CLASS_NAMES, INPUT_SIZE
from .overlay import blend_mask, letterbox_rgb, restore_mask
from .unet import image_tensor, load_checkpoint, load_checkpoint_with_source


class Segmenter:
    def __init__(self, checkpoint: Path, class_name: str):
        self.class_id = CLASS_NAMES.index(class_name)
        self.class_name = class_name
        source = checkpoint.with_name("unet_model.py")
        self.model = load_checkpoint_with_source(checkpoint, source) if source.is_file() else load_checkpoint(checkpoint)
        self.snapshot_only = getattr(self.model, "upsampling", None) == "upa"
        if self.snapshot_only:
            from .upa_cpu import CPUUpsampleAnything

            cache = Path(__file__).resolve().parents[1] / "artifacts" / "upa-runtime"
            self.upa = CPUUpsampleAnything(cache)

    def predict_snapshot(self, frame: np.ndarray, cancel: Event) -> np.ndarray:
        from .compare_upsampling import predict_native_upa

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        classes = predict_native_upa(
            self.model, rgb, torch.device("cpu"), partial(self.upa, cancel=cancel), radius=self.upa.radius,
        )
        return blend_mask(frame, classes == self.class_id)

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        if self.snapshot_only:
            return self.predict_snapshot(frame, Event())
        with torch.inference_mode():
            rgb, content = letterbox_rgb(frame, INPUT_SIZE)
            logits = self.model(image_tensor(rgb).unsqueeze(0))
            mask = (logits[0].argmax(dim=0) == self.class_id).to(torch.uint8).numpy()
        restored = restore_mask(mask, content, (frame.shape[1], frame.shape[0]))
        return blend_mask(frame, restored)
