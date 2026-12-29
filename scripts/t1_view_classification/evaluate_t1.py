# -*- coding: utf-8 -*-
"""T1 VIEW_CLASSIFICATION 统一评测脚本（依据实施说明 §7.5）。

用法：
    python evaluate_t1.py --split test --pred predictions_test.jsonl
    python evaluate_t1.py --split all --pred predictions.jsonl --out report.json

预测文件 JSONL，每行至少包含：
    {"sample_id": "...", "output": "A"}
（亦可使用 raw_output / prediction / answer 字段承载模型原始输出文本）

规则：
- 只接受去除首尾空白后恰为 A–J 的单个字母（大小写不敏感）；其余一律记为 invalid，不猜测纠正。
- 字母按该样本 options 映射回统一类别代码，与 target.class_code 比较。
- 指标：Accuracy、10 类固定标签集上的 Macro-F1、每类 Precision/Recall/F1/Support、混淆矩阵。
- 按 source_dataset 分层报告 accuracy / macro-F1；同时报告各 split 的类别分布与答案位置分布。
- 测试集不得用于训练、badcase mining、阈值调优或随机化策略选择。
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

TASK_DIR = Path(__file__).resolve().parents[2] / "tasks" / "T1_VIEW_CLASSIFICATION"
CLASS_CODES = ["PLAX", "PMPALA", "PSAX_MV", "PSAX_PM", "PSAX_APICAL", "A4C", "A5C", "SC4C", "A2C", "A3C"]
LETTERS = list("ABCDEFGHIJ")
CODE_RE = re.compile(r"（([A-Z0-9_]+)）$")
LETTER_RE = re.compile(r"^[A-Ja-j]$")


def load_jsonl(path: Path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception as e:
                raise ValueError(f"{path}:{ln} invalid JSON: {e}")
    return rows


def parse_raw_output(text):
    """返回 (letter or None, reason)。严格：strip 后必须是单个 A-J 字母。"""
    if text is None:
        return None, "missing_output"
    if not isinstance(text, str):
        text = str(text)
    s = text.strip()
    if s == "":
        return None, "empty_output"
    if LETTER_RE.match(s):
        return s.upper(), None
    if len(s) == 1 and s.upper() not in LETTERS:
        return None, "other_letter"
    return None, "not_single_letter_A_to_J"


def compute_metrics(y_true, y_pred, labels=CLASS_CODES):
    """y_true/y_pred: 类别代码列表（仅 valid 预测参与）。返回混淆矩阵与每类指标（labels 固定 10 类）。"""
    idx = {c: i for i, c in enumerate(labels)}
    n = len(labels)
    cm = [[0] * n for _ in range(n)]
    for t, p in zip(y_true, y_pred):
        cm[idx[t]][idx[p]] += 1
    per_class = {}
    f1s = []
    total = sum(sum(r) for r in cm)
    correct = sum(cm[i][i] for i in range(n))
    for i, c in enumerate(labels):
        tp = cm[i][i]
        support = sum(cm[i])
        pred_pos = sum(cm[j][i] for j in range(n))
        prec = tp / pred_pos if pred_pos else 0.0
        rec = tp / support if support else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        f1s.append(f1)
        per_class[c] = {
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1": round(f1, 6),
            "support": support,
            "predicted": pred_pos,
        }
    return {
        "n_valid": total,
        "n_correct": correct,
        "accuracy": round(correct / total, 6) if total else 0.0,
        "macro_f1": round(sum(f1s) / n, 6),
        "macro_f1_scope": f"{n} fixed classes (all T1 CLASS_CODES; absent/predicted classes contribute 0)",
        "per_class": per_class,
        "confusion_matrix": {"labels": labels, "matrix": cm},
    }


def evaluate(data_dir: Path, splits, pred_rows):
    # 载入数据
    samples_by_split = {}
    for sp in splits:
        p = data_dir / f"{sp}.jsonl"
        if not p.exists():
            raise FileNotFoundError(p)
        samples_by_split[sp] = load_jsonl(p)
    all_samples = [s for sp in splits for s in samples_by_split[sp]]
    by_id = {s["sample_id"]: s for s in all_samples}

    # 分布统计
    split_level_dist = {}
    for sp in splits:
        ss = samples_by_split[sp]
        split_level_dist[sp] = {
            "n_samples": len(ss),
            "by_class": dict(collections.Counter(s["target"]["class_code"] for s in ss)),
            "by_answer_letter": {l: sum(1 for s in ss if s["target"]["answer"] == l) for l in LETTERS},
            "by_source": dict(collections.Counter(s["source_dataset"] for s in ss)),
        }

    # 预测索引
    pred_by_id = {}
    dup_pred = 0
    unknown_pred = 0
    for r in pred_rows:
        sid = r.get("sample_id")
        if sid in pred_by_id:
            dup_pred += 1
        pred_by_id[sid] = r
        if sid not in by_id:
            unknown_pred += 1

    invalid_reasons = collections.Counter()
    missing = 0
    valid_pairs = []  # (sample, letter, pred_code)
    for s in all_samples:
        sid = s["sample_id"]
        if sid not in pred_by_id:
            missing += 1
            continue
        r = pred_by_id[sid]
        raw = None
        for k in ("output", "raw_output", "prediction", "answer", "response"):
            if k in r:
                raw = r[k]
                break
        letter, reason = parse_raw_output(raw)
        if letter is None:
            invalid_reasons[reason] += 1
            if reason not in ("empty_output", "not_single_letter_A_to_J", "other_letter", "missing_output"):
                invalid_reasons["unexpected"] += 1
            continue
        opt = s["options"].get(letter)
        m = CODE_RE.search(opt) if isinstance(opt, str) else None
        if not m:
            invalid_reasons["option_mapping_error"] += 1
            continue
        valid_pairs.append((s, letter, m.group(1)))

    result = {
        "evaluation_protocol": {
            "valid_output_format": "single letter A-J after strip (case-insensitive); everything else invalid and never guessed",
            "target": "target.class_code (authoritative); options[letter] parsed CLASS_CODE must equal it",
            "metrics": ["accuracy", "macro_f1 (10 fixed classes)", "per-class precision/recall/f1/support", "confusion_matrix"],
            "note": "test split must stay untouched for training/badcase mining/threshold or prompt selection",
        },
        "splits_evaluated": splits,
        "n_samples_total": len(all_samples),
        "n_predictions_total": len(pred_rows),
        "n_predictions_matched": len(all_samples) - missing,
        "n_predictions_unmatched_unknown_sample_id": unknown_pred,
        "duplicate_prediction_sample_ids": dup_pred,
        "n_missing_predictions": missing,
        "n_valid_predictions": len(valid_pairs),
        "n_invalid_predictions": sum(invalid_reasons.values()),
        "invalid_reason_counts": dict(invalid_reasons),
        "metrics_on_valid_predictions": compute_metrics([p[0]["target"]["class_code"] for p in valid_pairs], [p[2] for p in valid_pairs]),
        "accuracy_all_samples_invalid_as_wrong": round(
            sum(1 for s, _, c in valid_pairs if c == s["target"]["class_code"]) / len(all_samples), 6
        ) if all_samples else 0.0,
        "per_split": {},
        "per_source": {},
        "split_level_distribution": split_level_dist,
    }
    for sp in splits:
        ss = [x for x in valid_pairs if x[0]["split"] == sp]
        m = compute_metrics([x[0]["target"]["class_code"] for x in ss], [x[2] for x in ss])
        n_sp = len(samples_by_split[sp])
        m["n_split_samples"] = n_sp
        m["coverage_of_split"] = round(len(ss) / n_sp, 6) if n_sp else 0.0
        result["per_split"][sp] = m
    for src in sorted({s["source_dataset"] for s in all_samples}):
        ss = [x for x in valid_pairs if x[0]["source_dataset"] == src]
        m = compute_metrics([x[0]["target"]["class_code"] for x in ss], [x[2] for x in ss])
        m["n_source_samples"] = sum(1 for s in all_samples if s["source_dataset"] == src)
        result["per_source"][src] = m
    return result


def main():
    ap = argparse.ArgumentParser(description="T1 VIEW_CLASSIFICATION evaluation")
    ap.add_argument("--data-dir", default=str(TASK_DIR / "data"))
    ap.add_argument("--split", default="test", help="train|val|test|all|comma-separated (e.g. val,test)")
    ap.add_argument("--pred", required=True, help="predictions JSONL with sample_id + output")
    ap.add_argument("--out", default=None, help="optional path to write JSON report")
    args = ap.parse_args()
    data_dir = Path(args.data_dir)
    if args.split == "all":
        splits = ["train", "val", "test"]
    else:
        splits = [x.strip() for x in args.split.split(",") if x.strip()]
        for sp in splits:
            if sp not in ("train", "val", "test"):
                raise SystemExit(f"invalid split: {sp}")
    pred_rows = load_jsonl(Path(args.pred))
    report = evaluate(data_dir, splits, pred_rows)
    txt = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()