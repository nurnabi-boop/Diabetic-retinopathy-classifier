"""Evaluation metrics + plots for DR severity classification.

The headline metric for APTOS is Cohen's quadratic weighted kappa,
because errors between adjacent severity grades should cost less than
errors that jump several grades. We also report:

- per-class F1 (so we don't paper over the rare positive classes)
- confusion matrix (raw counts + row-normalized)
- macro-averaged ROC-AUC (one-vs-rest)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

from src.dataset import NUM_CLASSES

CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]


@dataclass
class EvalReport:
    qwk: float
    macro_f1: float
    per_class_f1: list[float]
    macro_auc: float
    confusion: np.ndarray  # [K, K]

    def as_dict(self) -> dict:
        return {
            "qwk": self.qwk,
            "macro_f1": self.macro_f1,
            "per_class_f1": list(self.per_class_f1),
            "macro_auc": self.macro_auc,
        }

    def pretty(self) -> str:
        lines = [
            f"QWK         = {self.qwk:.4f}",
            f"Macro F1    = {self.macro_f1:.4f}",
            f"Macro AUC   = {self.macro_auc:.4f}",
            "Per-class F1:",
        ]
        for name, score in zip(CLASS_NAMES, self.per_class_f1):
            lines.append(f"  {name:<14s} {score:.4f}")
        return "\n".join(lines)


def evaluate(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_proba: np.ndarray | None,
) -> EvalReport:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    qwk = cohen_kappa_score(y_true, y_pred, weights="quadratic")
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    per_class = f1_score(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        average=None,
        zero_division=0,
    )

    if y_proba is not None and len(np.unique(y_true)) > 1:
        try:
            macro_auc = roc_auc_score(
                y_true,
                y_proba,
                multi_class="ovr",
                average="macro",
                labels=list(range(NUM_CLASSES)),
            )
        except ValueError:
            # Happens when a class is missing from y_true in this fold
            macro_auc = float("nan")
    else:
        macro_auc = float("nan")

    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    return EvalReport(
        qwk=float(qwk),
        macro_f1=float(macro_f1),
        per_class_f1=[float(x) for x in per_class],
        macro_auc=float(macro_auc),
        confusion=cm,
    )


def plot_confusion_matrix(
    cm: np.ndarray, out_path: str | Path, normalize: bool = True
) -> None:
    """Save a confusion-matrix heatmap to disk."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if normalize:
        with np.errstate(divide="ignore", invalid="ignore"):
            cm_to_plot = cm.astype(np.float64) / cm.sum(axis=1, keepdims=True)
            cm_to_plot = np.nan_to_num(cm_to_plot)
        fmt = ".2f"
        title = "Confusion matrix (row-normalized)"
    else:
        cm_to_plot = cm
        fmt = "d"
        title = "Confusion matrix"

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm_to_plot,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=ax,
        cbar=True,
    )
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
