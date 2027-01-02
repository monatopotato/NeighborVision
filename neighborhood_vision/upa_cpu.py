"""Run the pinned UPA kernel on CPU with a bounded per-frame optimization."""

import ast
from pathlib import Path
from threading import Event

import numpy as np
import torch
from torch.nn import functional as F

from .compare_upsampling import official_upa_source


class CPUUpsampleAnything:
    radius = 3

    def __init__(self, cache: Path):
        source = official_upa_source(cache)
        tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
        # TorchVision is used only by the upstream DINO example, outside the UPA kernel.
        tree.body = [
            node for node in tree.body
            if not (isinstance(node, ast.Import) and any(item.name == "torchvision.transforms" for item in node.names))
        ]
        upstream = {"__name__": "_neighborvision_upa"}
        exec(compile(tree, str(source), "exec"), upstream)
        self.kernel = upstream["LearnablePixelwiseAnisoJBU_NoParent"]

    def __call__(self, rgb: np.ndarray, probabilities: torch.Tensor, *, cancel: Event) -> torch.Tensor:
        if cancel.is_set():
            raise InterruptedError("Prediction stopped")
        low_h, low_w = probabilities.shape[-2:]
        guide = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).unsqueeze(0).float().div_(255)
        fit_size = (low_h * 2, low_w * 2)
        fit_guide = F.interpolate(guide, size=fit_size, mode="area")
        low_rgb = F.interpolate(fit_guide, size=(low_h, low_w), mode="bicubic", align_corners=False)
        kernel = self.kernel(low_h, low_w, scale=2, R_max=self.radius, eval_Nn_chunk=16, use_autocast=False)
        optimizer = torch.optim.Adam(kernel.parameters(), lr=0.1)

        # Fit on a 2x RGB guide, then apply the same official kernel on the native grid.
        for _ in range(6):
            if cancel.is_set():
                raise InterruptedError("Prediction stopped")
            optimizer.zero_grad(set_to_none=True)
            loss = F.l1_loss(kernel(low_rgb, fit_guide), fit_guide)
            loss.backward()
            optimizer.step()

        if cancel.is_set():
            raise InterruptedError("Prediction stopped")
        kernel.scale = rgb.shape[0] // low_h
        kernel.eval()
        with torch.no_grad():
            return kernel(probabilities, guide)
