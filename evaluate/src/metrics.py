# -*- coding: utf-8 -*-
"""指标计算：全部基于 sklearn.metrics，显式固定类别标签集合。

解析失败的样本以哨兵标签 "__PARSE_FAILED__" 作为预测值参与计算：
- accuracy 记为错误；
- 该样本计入真实类别的 support / FN（降低 recall），但不会成为任何类别的预测；
- 指标分母始终为完整测试集样本数。
"""
from __future__ import annotations

import collections

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

PARSE_FAILED_LABEL = "__PARSE_FAILED__"


def _to_arrays(y_true, y_pred):
    return list(y_true), [p if p is not None else PARSE_FAILED_LABEL for p in y_pred]


def compute_metrics(y_true, y_pred, labels: list[str]) -> dict:
    """在固定标签集合 labels 上计算总体指标、逐类别指标与混淆矩阵（原始浮点数）。"""
    y_true, y_pred = _to_arrays(y_true, y_pred)
    n_samples = len(y_true)
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    per_class = {}
    for i, cls in enumerate(labels):
        per_class[cls] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
            "predicted_count": int(cm[:, i].sum()),
        }

    return {
        "n_samples": n_samples,
        "n_correct": int(correct),
        "labels": list(labels),
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "macro_recall": float(macro_r),
        "macro_precision": float(macro_p),
        "weighted_recall": float(weighted_r),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def compute_source_metrics(records: list[dict], labels: list[str]) -> dict:
    """按数据来源分层统计。

    - 每个来源实际包含的类别（support > 0）单独计算 macro-F1，并在字段名中明确范围；
    - 同时给出固定 10 类标签口径下的 full_labels_macro_f1，便于对照；
    - 记录来源内实际类别及各类 support，避免把局部 Macro-F1 与完整测试集混淆。
    """
    by_source = collections.defaultdict(list)
    for r in records:
        by_source[r["source_dataset"]].append(r)

    out = {}
    for source, recs in sorted(by_source.items()):
        y_true = [r["ground_truth_class"] for r in recs]
        y_pred = [r["predicted_class"] for r in recs]
        support_all = collections.Counter(y_true)
        present_labels = [c for c in labels if support_all.get(c, 0) > 0]
        present_metrics = compute_metrics(y_true, y_pred, present_labels)
        full_metrics = compute_metrics(y_true, y_pred, labels)
        out[source] = {
            "n_samples": len(recs),
            "n_correct": full_metrics["n_correct"],
            "accuracy": full_metrics["accuracy"],
            "labels_present": present_labels,
            "classes_absent": [c for c in labels if c not in present_labels],
            "class_support": {c: int(support_all.get(c, 0)) for c in labels},
            "present_classes_macro_f1": present_metrics["macro_f1"],
            "present_classes_macro_recall": present_metrics["macro_recall"],
            "present_classes_weighted_f1": present_metrics["weighted_f1"],
            "full_labels_macro_f1": full_metrics["macro_f1"],
            "full_labels_macro_recall": full_metrics["macro_recall"],
            "full_labels_weighted_f1": full_metrics["weighted_f1"],
            "present_classes_per_class": present_metrics["per_class"],
            "present_classes_confusion_matrix": present_metrics["confusion_matrix"],
            "metric_scope_note": (
                "present_classes_macro_f1 仅在来源内实际出现的类别上平均，"
                "不可与完整测试集 10 类 Macro-F1 直接比较；"
                "full_labels_macro_f1 为固定 10 类标签口径（缺失类 support=0）。"
            ),
        }
    return out


def classification_report(metrics: dict) -> dict:
    """由 metrics 生成逐类别报告结构。"""
    return {
        "labels": metrics["labels"],
        "per_class": metrics["per_class"],
        "macro_avg": {
            "precision": metrics["macro_precision"],
            "recall": metrics["macro_recall"],
            "f1": metrics["macro_f1"],
            "support": metrics["n_samples"],
        },
        "weighted_avg": {
            "f1": metrics["weighted_f1"],
        },
        "accuracy": metrics["accuracy"],
        "confusion_matrix": metrics["confusion_matrix"],
    }


def recompute_from_records(records: list[dict], labels: list[str]) -> dict:
    """从 predictions 记录重新计算总体指标（用于一致性校验）。"""
    y_true = [r["ground_truth_class"] for r in records]
    y_pred = [r["predicted_class"] for r in records]
    return compute_metrics(y_true, y_pred, labels)
