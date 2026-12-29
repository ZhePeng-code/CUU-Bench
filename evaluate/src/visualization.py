# -*- coding: utf-8 -*-
"""结果可视化与表格导出：混淆矩阵 CSV/PNG、逐类别指标 CSV。"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_confusion_matrix_csv(cm: list[list[int]], labels: list[str], path: Path) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\pred"] + labels)
        for cls, row in zip(labels, cm):
            writer.writerow([cls] + row)


def plot_confusion_matrix_png(cm: list[list[int]], labels: list[str], path: Path, title: str = "") -> None:
    mat = np.asarray(cm, dtype=float)
    fig_size = max(8, len(labels) * 0.75)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85), dpi=150)
    im = ax.imshow(mat, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    if title:
        ax.set_title(title)
    thresh = mat.max() / 2.0 if mat.size and mat.max() > 0 else 0.5
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = int(mat[i, j])
            ax.text(
                j,
                i,
                str(val),
                ha="center",
                va="center",
                fontsize=8,
                color="white" if mat[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_per_class_metrics_csv(metrics: dict, path: Path) -> None:
    labels = metrics["labels"]
    per_class = metrics["per_class"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class_code", "precision", "recall", "f1", "support", "predicted_count"])
        for cls in labels:
            m = per_class[cls]
            writer.writerow(
                [
                    cls,
                    m["precision"],
                    m["recall"],
                    m["f1"],
                    m["support"],
                    m["predicted_count"],
                ]
            )
