"""Grad-CAM pour ResNet18 fine-tune sur les polices.

Visualise les regions du glyphe sur lesquelles le modele se base pour decider
quelle police c'est. Backward de la classe predite par le `fc` 16 classes
jusqu'a la sortie de `layer4` (derniere conv layer), puis ponderation des
feature maps par les gradients moyennes.
"""

from __future__ import annotations

import matplotlib.cm as cm
import numpy as np
import torch
import torch.nn as nn
from PIL import Image


def compute_grad_cam(
    model: nn.Module,
    image_tensor: torch.Tensor,
    target_class: int | None = None,
) -> tuple[np.ndarray, int]:
    """Calcule une heatmap Grad-CAM normalisee dans [0, 1] sur la couche layer4.

    Args:
        model: ResNet18 fine-tune (fc -> N_classes).
        image_tensor: tensor (1, 3, 224, 224) deja normalise.
        target_class: classe a expliquer. Si None, utilise la classe predite.

    Returns:
        (heatmap [H, W], target_class_used).
    """
    model.eval()
    x = image_tensor.clone().detach().requires_grad_(True)

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def fwd_hook(_module, _inp, out):
        activations.append(out)

    def bwd_hook(_module, _grad_in, grad_out):
        gradients.append(grad_out[0])

    fwd = model.layer4.register_forward_hook(fwd_hook)
    bwd = model.layer4.register_full_backward_hook(bwd_hook)

    try:
        logits = model(x)  # (1, N_classes)
        if target_class is None:
            target_class = int(logits.argmax(dim=1).item())

        model.zero_grad()
        logits[0, target_class].backward()

        act = activations[0].detach()  # (1, C, H, W)
        grad = gradients[0].detach()  # (1, C, H, W)

        # Poids = moyenne globale des gradients par canal
        weights = grad.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = (weights * act).sum(dim=1).squeeze(0)  # (H, W)
        cam = torch.relu(cam)
        cam_max = cam.max().item()
        if cam_max > 0:
            cam = cam / cam_max
    finally:
        fwd.remove()
        bwd.remove()

    return cam.cpu().numpy(), int(target_class)


def make_gradcam_overlay(
    pil_image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    colormap: str = "jet",
) -> Image.Image:
    """Superpose une heatmap coloree (colormap) sur une image originale.

    Args:
        pil_image: image PIL (niveaux de gris ou RGB), toute taille.
        heatmap: array (h, w) normalise [0, 1].
        alpha: opacite de la heatmap (0 = invisible, 1 = opaque).
        colormap: nom matplotlib (jet, hot, viridis, inferno...).

    Returns:
        PIL.Image RGB de la taille de pil_image avec overlay.
    """
    target_size = pil_image.size  # (W, H)
    heatmap_uint8 = (np.clip(heatmap, 0, 1) * 255).astype(np.uint8)
    heatmap_pil = Image.fromarray(heatmap_uint8, mode="L").resize(
        target_size, Image.BILINEAR
    )
    heatmap_resized = np.array(heatmap_pil) / 255.0

    cmap = cm.get_cmap(colormap)
    heatmap_rgb = (cmap(heatmap_resized)[:, :, :3] * 255).astype(np.uint8)

    image_rgb = np.array(pil_image.convert("RGB"))
    overlay = (alpha * heatmap_rgb + (1 - alpha) * image_rgb).astype(np.uint8)
    return Image.fromarray(overlay)
