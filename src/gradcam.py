"""Grad-CAM helpers for DR predictions.

We use pytorch-grad-cam. The trickiest part is choosing a target layer
on the EfficientNet backbone — for `tf_efficientnet_b3.*` from timm the
last `conv_head` (just before global pooling) is a good Grad-CAM target.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from src.dataset import IMAGENET_MEAN, IMAGENET_STD
from src.model import DRModel


def _denorm_to_uint8(tensor: torch.Tensor) -> np.ndarray:
    """Reverse ImageNet normalization on a [3, H, W] tensor → uint8 RGB."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = (tensor.detach().cpu() * std + mean).clamp(0, 1)
    return (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def _pick_target_layer(model: DRModel) -> torch.nn.Module:
    """timm EfficientNet exposes either `conv_head` or final block."""
    backbone = model.backbone
    if hasattr(backbone, "conv_head"):
        return backbone.conv_head
    if hasattr(backbone, "blocks") and len(backbone.blocks) > 0:
        return backbone.blocks[-1]
    raise RuntimeError(
        "Could not find a Grad-CAM target layer on this backbone. "
        "Pass one explicitly via target_layer=..."
    )


def gradcam_overlay(
    model: DRModel,
    image_tensor: torch.Tensor,
    class_idx: int | None = None,
    target_layer: torch.nn.Module | None = None,
    device: str | torch.device = "cpu",
) -> tuple[np.ndarray, int]:
    """Run Grad-CAM and return (overlay_uint8, predicted_class).

    Parameters
    ----------
    model:
        DRModel with the softmax head. Ordinal heads are not natively
        supported by pytorch-grad-cam's class targets; if you need it,
        wrap the head to output K logits first.
    image_tensor:
        [3, H, W] tensor (already preprocessed + normalized).
    class_idx:
        Class to attribute. If None, uses the model's argmax.
    target_layer:
        Override the default target layer if you know better.
    """
    model.eval()
    if model.cfg.head != "softmax":
        raise ValueError(
            "gradcam_overlay currently expects a softmax-head model; "
            "the ordinal head produces K-1 binary outputs."
        )

    if target_layer is None:
        target_layer = _pick_target_layer(model)

    if image_tensor.dim() != 3:
        raise ValueError(f"expected [3, H, W] tensor, got {tuple(image_tensor.shape)}")

    input_batch = image_tensor.unsqueeze(0).to(device)
    model = model.to(device)

    with torch.no_grad():
        logits = model(input_batch)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())

    cam = GradCAM(model=model, target_layers=[target_layer])
    grayscale_cam = cam(
        input_tensor=input_batch,
        targets=[ClassifierOutputTarget(class_idx)],
    )[0]

    rgb_uint8 = _denorm_to_uint8(image_tensor)
    rgb_float = rgb_uint8.astype(np.float32) / 255.0
    overlay = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True)
    return overlay, class_idx


def save_overlay(overlay: np.ndarray, out_path: str | Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
