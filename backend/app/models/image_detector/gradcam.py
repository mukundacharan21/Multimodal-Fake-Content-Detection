"""Grad-CAM for the image detector (notebook cell 11, unchanged maths).

Target layer: ``backbone[-1]`` (ResNet50 ``layer4``). The backward pass starts from the model's
single output logit (the FAKE logit), so the heatmap shows regions whose activations most
increased the fake score, whatever the final label is.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from .architecture import IMG_SIZE


class GradCAM:
    def __init__(self, model: nn.Module):
        self.model = model.module if isinstance(model, nn.DataParallel) else model
        self._acts = None
        self._grads = None
        target_layer = list(self.model.backbone.children())[-1]           
        self._handles = [
            target_layer.register_forward_hook(self._fwd_hook),
            target_layer.register_full_backward_hook(self._bwd_hook),
        ]

    def _fwd_hook(self, module, inp, out):
        self._acts = out.detach()

    def _bwd_hook(self, module, grad_in, grad_out):
        self._grads = grad_out[0].detach()

    def remove(self) -> None:
        for h in self._handles:
            h.remove()

    def generate(self, x: torch.Tensor, device: torch.device) -> np.ndarray:
        self.model.eval()
        x = x.to(device)
        with torch.enable_grad():
            x.requires_grad_(False)
            logit = self.model(x)
            self.model.zero_grad()
            logit.sum().backward()
        weights = self._grads.mean(dim=[2, 3], keepdim=True)                      
        cam = (weights * self._acts).sum(dim=1, keepdim=True)                     
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().float().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        self._acts = self._grads = None
        self.model.zero_grad(set_to_none=True)
        return cam


def colorize(cam: np.ndarray) -> Image.Image:
    import matplotlib.cm as cm

    heat = (cm.jet(cam)[:, :, :3] * 255).astype(np.uint8)
    return Image.fromarray(heat)


def overlay_gradcam(image: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Notebook ``overlay_gradcam``: jet colour map blended onto the 224x224 display image."""
    heatmap = colorize(cam).resize(image.size, Image.BILINEAR)
    return Image.blend(image.convert("RGB"), heatmap, alpha=alpha)
