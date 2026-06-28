"""Gradio demo: upload a fundus image, get severity prediction + Grad-CAM.

Loads a checkpoint produced by `python -m src.train` (defaults to
models/fold0.pt). Set DR_CHECKPOINT to override.

Run with:
    python app.py
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch

from src.dataset import IMAGENET_MEAN, IMAGENET_STD, val_transforms
from src.evaluate import CLASS_NAMES
from src.gradcam import gradcam_overlay
from src.model import DRModel, ModelConfig
from src.preprocessing import ben_graham

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEFAULT_CHECKPOINT = Path(os.environ.get("DR_CHECKPOINT", "models/fold0.pt"))
IMAGE_SIZE = 384
BEN_SIZE = 512


def _load_model(ckpt_path: Path) -> DRModel:
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"checkpoint not found: {ckpt_path}. Train one with "
            "`python -m src.train --folds 0` or set DR_CHECKPOINT."
        )
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg_dict = ckpt.get("cfg", {})
    head = cfg_dict.get("head", "softmax")
    backbone = cfg_dict.get("backbone", "tf_efficientnet_b3.ns_jft_in1k")
    if head != "softmax":
        # The Gradio demo uses Grad-CAM, which needs softmax head.
        # An ordinal-trained checkpoint can't be visualized this way.
        raise ValueError(
            f"checkpoint has head='{head}'; Gradio demo requires softmax."
        )
    model = DRModel(ModelConfig(backbone=backbone, pretrained=False, head=head))
    model.load_state_dict(ckpt["state_dict"])
    model.eval().to(DEVICE)
    return model


def _preprocess_for_model(rgb: np.ndarray) -> torch.Tensor:
    """rgb is uint8 [H, W, 3] from gr.Image. Returns [3, H, W] tensor."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ben = ben_graham(bgr, image_size=BEN_SIZE)
    ben_rgb = cv2.cvtColor(ben, cv2.COLOR_BGR2RGB)
    out = val_transforms(IMAGE_SIZE)(image=ben_rgb)["image"]
    return out  # [3, H, W] float32


_model: DRModel | None = None


def _get_model() -> DRModel:
    global _model
    if _model is None:
        _model = _load_model(DEFAULT_CHECKPOINT)
    return _model


def predict(image: np.ndarray):
    if image is None:
        return {}, None, "Please upload a fundus image."
    model = _get_model()
    tensor = _preprocess_for_model(image)
    with torch.no_grad():
        logits = model(tensor.unsqueeze(0).to(DEVICE))
        probs = model.predict_proba(logits).cpu().numpy()[0]

    confidences = {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}
    pred_idx = int(np.argmax(probs))
    overlay, _ = gradcam_overlay(model, tensor, class_idx=pred_idx, device=DEVICE)
    note = (
        f"Predicted: **{CLASS_NAMES[pred_idx]}** "
        f"(confidence {probs[pred_idx]:.2%})\n\n"
        "Disclaimer: research demo — not a medical device."
    )
    return confidences, overlay, note


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Diabetic Retinopathy Severity") as demo:
        gr.Markdown(
            "## Diabetic Retinopathy Severity Classifier\n"
            "Upload a retinal fundus image. The model returns a 5-class "
            "severity prediction (No DR / Mild / Moderate / Severe / "
            "Proliferative) and a Grad-CAM heatmap showing the regions "
            "that drove the decision."
        )
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="numpy", label="Fundus image")
                btn = gr.Button("Predict", variant="primary")
            with gr.Column():
                conf = gr.Label(num_top_classes=5, label="Class confidences")
                cam = gr.Image(label="Grad-CAM overlay")
                note = gr.Markdown()
        btn.click(predict, inputs=inp, outputs=[conf, cam, note])
    return demo


if __name__ == "__main__":
    build_ui().launch()
