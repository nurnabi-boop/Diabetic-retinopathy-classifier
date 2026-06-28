"""Model factory.

Two heads we want to compare in the methodology section:

1. `softmax`  - 5-way categorical, the standard framing.
2. `ordinal`  - K-1 binary heads, one per cumulative threshold (Frank &
   Hall 2001). Output unit k predicts P(y > k). At inference, the
   predicted class is sum(p_k > 0.5).

The ordinal head reflects the fact that DR severity is an ordered
scale, and helps the network avoid swapping nearby classes (a Severe
predicted as Moderate is much less wrong than as No DR; quadratic
weighted kappa rewards that).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.dataset import NUM_CLASSES

HeadType = Literal["softmax", "ordinal"]


@dataclass
class ModelConfig:
    backbone: str = "tf_efficientnet_b3.ns_jft_in1k"
    pretrained: bool = True
    head: HeadType = "softmax"
    drop_rate: float = 0.3
    drop_path_rate: float = 0.2


class DRModel(nn.Module):
    """EfficientNet (or any timm backbone) with a configurable head."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.backbone = timm.create_model(
            cfg.backbone,
            pretrained=cfg.pretrained,
            num_classes=0,  # remove classifier; we keep pooled features
            global_pool="avg",
            drop_rate=cfg.drop_rate,
            drop_path_rate=cfg.drop_path_rate,
        )
        feat_dim = self.backbone.num_features

        if cfg.head == "softmax":
            self.head = nn.Linear(feat_dim, NUM_CLASSES)
        elif cfg.head == "ordinal":
            # K-1 binary outputs: P(y > 0), P(y > 1), P(y > 2), P(y > 3)
            self.head = nn.Linear(feat_dim, NUM_CLASSES - 1)
        else:
            raise ValueError(f"unknown head: {cfg.head}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        return self.head(feats)

    def predict_class(self, logits: torch.Tensor) -> torch.Tensor:
        """Map raw head outputs to integer class predictions in [0, K-1]."""
        if self.cfg.head == "softmax":
            return logits.argmax(dim=1)
        # ordinal: sum of P(y > k) > 0.5 thresholds
        probs = torch.sigmoid(logits)
        return (probs > 0.5).sum(dim=1).clamp(0, NUM_CLASSES - 1)

    def predict_proba(self, logits: torch.Tensor) -> torch.Tensor:
        """Class-probability matrix [B, K] for AUC / confidence display."""
        if self.cfg.head == "softmax":
            return F.softmax(logits, dim=1)
        # ordinal: derive class probabilities from cumulative ones
        cum = torch.sigmoid(logits)  # [B, K-1] = P(y > k)
        # P(y == 0) = 1 - P(y > 0)
        # P(y == k) = P(y > k-1) - P(y > k), 0 < k < K-1
        # P(y == K-1) = P(y > K-2)
        zeros_col = torch.zeros_like(cum[:, :1])
        ones_col = torch.ones_like(cum[:, :1])
        cum_full = torch.cat([ones_col, cum, zeros_col], dim=1)  # [B, K+1]
        probs = cum_full[:, :-1] - cum_full[:, 1:]
        return probs.clamp(min=0)


def ordinal_targets(labels: torch.Tensor, num_classes: int = NUM_CLASSES) -> torch.Tensor:
    """Convert integer labels to cumulative binary targets.

    label 2 -> [1, 1, 0, 0]  meaning y>0, y>1, y>2 (no), y>3 (no)
    """
    k = num_classes - 1
    arange = torch.arange(k, device=labels.device).unsqueeze(0)  # [1, K-1]
    return (labels.unsqueeze(1) > arange).float()


class OrdinalBCELoss(nn.Module):
    """BCE-with-logits over the K-1 cumulative thresholds."""

    def __init__(self, weight: torch.Tensor | None = None) -> None:
        super().__init__()
        self.weight = weight  # per-class weights, broadcast across thresholds

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        targets = ordinal_targets(labels, num_classes=logits.shape[1] + 1)
        # Per-sample weighting using the original class-weight vector.
        # This keeps the API symmetric with weighted CE.
        if self.weight is not None:
            w = self.weight.to(logits.device)[labels].unsqueeze(1)  # [B, 1]
            loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
            return (loss * w).mean()
        return F.binary_cross_entropy_with_logits(logits, targets)


def build_loss(
    head: HeadType, class_weights: torch.Tensor | None
) -> nn.Module:
    if head == "softmax":
        return nn.CrossEntropyLoss(weight=class_weights)
    return OrdinalBCELoss(weight=class_weights)
