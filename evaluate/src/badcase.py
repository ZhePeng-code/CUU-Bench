# -*- coding: utf-8 -*-
"""Badcase 构建、统计与筛选分析工具。

用法（对已完成的实验目录做筛选/导出/统计）：
  python evaluate/src/badcase.py --results-dir evaluate/results/baseline/<exp_id> \
      [--true-class A2C] [--pred-class A4C] [--source CAMUS] \
      [--error-type parse_failure] [--pair A2C->A4C] \
      [--export-csv badcases_filtered.csv] [--summary]

约束：仅用于错误分析，不回写标签、不回流训练集。
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path

ERROR_TYPES = [
    "wrong_classification",
    "invalid_answer",
    "parse_failure",
    "multiple_answers",
    "empty_output",
]


def determine_error_type(record: dict) -> str:
    status = record.get("parse_status")
    if status == "ok":
        return "wrong_classification"
    if status in ("invalid_answer", "parse_failure", "multiple_answers", "empty_output"):
        return status
    return "parse_failure"


def build_badcase_record(pred: dict) -> dict:
    return {
        "sample_id": pred["sample_id"],
        "image_path": pred["image_path"],
        "source_dataset": pred["source_dataset"],
        "question": pred["question"],
        "options": pred["options"],
        "option_order": pred["option_order"],
        "ground_truth_answer": pred["ground_truth_answer"],
        "ground_truth_class": pred["ground_truth_class"],
        "predicted_answer": pred["predicted_answer"],
        "predicted_class": pred["predicted_class"],
        "raw_model_output": pred["raw_model_output"],
        "parse_status": pred["parse_status"],
        "parse_detail": pred.get("parse_detail", ""),
        "error_type": determine_error_type(pred),
        "inference_time": pred["inference_time"],
    }


def build_badcase_summary(badcases: list[dict], labels: list[str]) -> dict:
    by_true = collections.Counter(b["ground_truth_class"] for b in badcases)
    by_pred = collections.Counter(b["predicted_class"] for b in badcases)
    by_source = collections.Counter(b["source_dataset"] for b in badcases)
    by_error = collections.Counter(b["error_type"] for b in badcases)
    pairs = collections.Counter(
        f"{b['ground_truth_class']}->{b['predicted_class']}"
        for b in badcases
        if b["predicted_class"] is not None
    )
    return {
        "n_badcases": len(badcases),
        "by_true_class": {c: int(by_true.get(c, 0)) for c in labels},
        "by_predicted_class": {
            **{c: int(by_pred.get(c, 0)) for c in labels},
            "__UNPARSEABLE__": int(sum(v for k, v in by_pred.items() if k is None)),
        },
        "by_source_dataset": dict(sorted(by_source.items())),
        "by_error_type": {t: int(by_error.get(t, 0)) for t in ERROR_TYPES},
        "top_confusion_pairs": [
            {"pair": p, "ground_truth": p.split("->")[0], "predicted": p.split("->")[1], "count": int(n)}
            for p, n in pairs.most_common()
        ],
    }


def filter_badcases(
    badcases: list[dict],
    true_class: str | None = None,
    pred_class: str | None = None,
    source: str | None = None,
    error_type: str | None = None,
    pair: str | None = None,
) -> list[dict]:
    out = []
    for b in badcases:
        if true_class and b["ground_truth_class"] != true_class:
            continue
        if pred_class:
            if pred_class in ("None", "UNPARSEABLE") and b["predicted_class"] is None:
                pass
            elif b["predicted_class"] != pred_class:
                continue
        if source and b["source_dataset"] != source:
            continue
        if error_type and b["error_type"] != error_type:
            continue
        if pair:
            gt, _, pred = pair.partition("->")
            if b["ground_truth_class"] != gt or (b["predicted_class"] or "") != pred:
                continue
        out.append(b)
    return out


def export_csv(badcases: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "sample_id",
        "image_path",
        "source_dataset",
        "ground_truth_answer",
        "ground_truth_class",
        "predicted_answer",
        "predicted_class",
        "error_type",
        "parse_status",
        "parse_detail",
        "raw_model_output",
        "inference_time",
    ]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for b in badcases:
            row = dict(b)
            if isinstance(row.get("image_path"), list):
                row["image_path"] = ";".join(row["image_path"])
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description="T1 Badcase 筛选/导出/统计工具")
    parser.add_argument("--results-dir", required=True, help="实验目录，含 badcases.jsonl")
    parser.add_argument("--true-class", default=None)
    parser.add_argument("--pred-class", default=None)
    parser.add_argument("--source", default=None)
    parser.add_argument("--error-type", default=None, choices=ERROR_TYPES)
    parser.add_argument("--pair", default=None, help="真实类别->预测类别，如 A2C->A4C")
    parser.add_argument("--export-csv", default=None)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    badcases = [json.loads(l) for l in open(results_dir / "badcases.jsonl", encoding="utf-8") if l.strip()]
    filtered = filter_badcases(
        badcases,
        true_class=args.true_class,
        pred_class=args.pred_class,
        source=args.source,
        error_type=args.error_type,
        pair=args.pair,
    )
    print(f"badcases total={len(badcases)}, filtered={len(filtered)}")
    if args.export_csv:
        export_csv(filtered, args.export_csv)
        print(f"exported CSV: {args.export_csv}")
    if args.summary:
        metrics = json.loads((results_dir / "metrics.json").read_text(encoding="utf-8"))
        print(json.dumps(build_badcase_summary(badcases, metrics["labels"]), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
