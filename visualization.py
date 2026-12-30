"""Matplotlib plotting helpers for hand skeletons, confusion matrices, and metrics."""

from __future__ import annotations

from typing import List
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def plot_hand_skeleton(row: pd.Series, title: str = "Hand Landmark Skeleton") -> plt.Figure:
    """Plot a 2D projection of the 21 hand landmarks from a dataset row."""
    xs = np.array([row[f"x{i}"] for i in range(21)], dtype=float)
    ys = np.array([-row[f"y{i}"] for i in range(21)], dtype=float)

    fig, ax = plt.subplots(figsize=(5, 5))
    for u, v in HAND_CONNECTIONS:
        ax.plot([xs[u], xs[v]], [ys[u], ys[v]], color="#2563EB", linewidth=2.0, alpha=0.85)

    ax.scatter(xs, ys, c="#DC2626", s=45, zorder=3)
    ax.scatter([xs[0]], [ys[0]], c="#111827", s=80, zorder=4, label="Wrist (0)")
    ax.set_title(title)
    ax.set_xlabel("Normalized X")
    ax.set_ylabel("Normalized -Y")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best")
    fig.tight_layout()
    return fig


def plot_confusion_matrix(cm: np.ndarray, labels: List[str]) -> plt.Figure:
    """Plot a labeled confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(7, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted Sign")
    ax.set_ylabel("True Sign")
    ax.set_title("Confusion Matrix")

    thresh = cm.max() / 2.0 if cm.size and cm.max() > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j])
            color = "white" if val > thresh else "#111827"
            ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=9)

    fig.tight_layout()
    return fig


def plot_probabilities(classes: List[str], probs: np.ndarray) -> plt.Figure:
    """Plot horizontal bar chart of predicted class probabilities."""
    order = np.argsort(probs)
    sorted_classes = [classes[i] for i in order]
    sorted_probs = probs[order]

    fig, ax = plt.subplots(figsize=(6, 3.8))
    bars = ax.barh(sorted_classes, sorted_probs, color="#0F766E")
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Confidence")
    ax.set_title("Sign Prediction Probabilities")
    for bar, p in zip(bars, sorted_probs):
        ax.text(min(p + 0.02, 0.98), bar.get_y() + bar.get_height() / 2, f"{p:.2f}", va="center", fontsize=9)
    fig.tight_layout()
    return fig
