# -*- coding: utf-8 -*-
"""T1 评估主入口：推理 -> 解析 -> 指标 -> 结果/Badcase 保存 -> 一致性校验。

用法：
  python evaluate/src/evaluator.py --config evaluate/config/baseline.yaml
  python evaluate/src/evaluator.py --config evaluate/config/baseline.yaml \
      --model-path /path/to/model --experiment-group full_sft --experiment-name xxx
  python evaluate/src/evaluator.py --recompute-from evaluate/results/baseline/<exp_id>
"""
from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import logging
import math
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

import yaml

from answer_parser import parse_answer
from badcase import build_badcase_record, build_badcase_summary, determine_error_type
from data_loader import (
    get_project_root,
    image_abs_path,
    load_config,
    load_jsonl,
    load_label_schema,
    load_samples,
    resolve_media_root,
    sha256_file,
)
from metrics import (
    classification_report,
    compute_metrics,
    compute_source_metrics,
    recompute_from_records,
)
from model_loader import build_vllm_engine, collect_environment_info, collect_model_info, nvidia_smi_summary
from visualization import (
    plot_confusion_matrix_png,
    save_confusion_matrix_csv,
    save_per_class_metrics_csv,
)

logger = logging.getLogger("t1_evaluate")


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def setup_logging(exp_dir: Path) -> None:
    log_dir = exp_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(log_dir / "evaluation.log", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)


def create_experiment_dir(cfg: dict) -> Path:
    exp = cfg["experiment"]
    group = exp.get("group", "baseline")
    exp_id = exp.get("experiment_id")
    if not exp_id:
        exp_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{exp.get('name', 'experiment')}"
    base_dir = Path(exp["results_root"]) / group
    base_dir.mkdir(parents=True, exist_ok=True)
    exp_dir = base_dir / exp_id
    if exp_dir.exists():
        idx = 2
        while (base_dir / f"{exp_id}_{idx}").exists():
            idx += 1
        exp_dir = base_dir / f"{exp_id}_{idx}"
    exp_dir.mkdir(parents=True, exist_ok=False)
    return exp_dir


def code_version_snapshot() -> dict:
    root = get_project_root()
    snapshot = {"project_root": str(root), "evaluate_files_sha256": {}}
    for sub in ("evaluate/src", "evaluate/config"):
        d = root / sub
        if d.exists():
            for p in sorted(d.glob("*")):
                if p.is_file():
                    snapshot["evaluate_files_sha256"][str(p.relative_to(root))] = sha256_file(p)
    try:
        import subprocess

        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(root), capture_output=True, text=True, timeout=5
        )
        snapshot["git_commit"] = out.stdout.strip() if out.returncode == 0 else None
    except Exception:
        snapshot["git_commit"] = None
    return snapshot


def validate_samples(samples: list[dict], schema: dict, media_root: Path) -> dict:
    """数据自检：不修改数据，只做校验。"""
    codes = schema["_class_codes"]
    errors = []
    n_images_missing = 0
    for s in samples:
        sid = s.get("sample_id", "<no-id>")
        if "options" not in s or "option_order" not in s or "target" not in s:
            errors.append(f"{sid}: 缺少 options/option_order/target")
            continue
        if set(s["options"].keys()) != set(s["option_order"]):
            errors.append(f"{sid}: options 键与 option_order 不一致")
        ans = s["target"].get("answer")
        gt_cls = s["target"].get("class_code")
        if gt_cls not in codes:
            errors.append(f"{sid}: target.class_code={gt_cls} 不在 label_schema 类别集合中")
        opt_text = s["options"].get(ans, "")
        if gt_cls and gt_cls not in opt_text:
            errors.append(f"{sid}: options[target.answer] 与 target.class_code 不一致")
        img = image_abs_path(s, media_root)
        if not img.exists():
            n_images_missing += 1
            errors.append(f"{sid}: 图像不存在 {img}")
    return {
        "n_checked": len(samples),
        "n_errors": len(errors),
        "n_images_missing": n_images_missing,
        "errors_preview": errors[:20],
    }


def build_dataset_info(cfg: dict, samples: list[dict], schema: dict, validation: dict) -> dict:
    meta_path = Path(cfg["paths"]["dataset_info"])
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    labels = schema["_class_codes"]
    class_dist = collections.Counter(s["target"]["class_code"] for s in samples)
    source_dist = collections.Counter(s["source_dataset"] for s in samples)
    source_class = collections.defaultdict(collections.Counter)
    answer_dist = collections.Counter(s["target"]["answer"] for s in samples)
    option_order_count = collections.Counter(tuple(s["option_order"]) for s in samples)
    for s in samples:
        source_class[s["source_dataset"]][s["target"]["class_code"]] += 1
    return {
        "task_id": meta.get("task_id", "VIEW_CLASSIFICATION"),
        "dataset_version": {
            "label_schema_version": schema.get("label_schema_version"),
            "class_set_version": schema.get("class_set_version"),
            "mapping_version": schema.get("mapping_version"),
            "code_commit_or_version": meta.get("code_commit_or_version"),
            "build_timestamp": meta.get("build_timestamp"),
            "dataset_info_sha256": sha256_file(meta_path) if meta_path.exists() else None,
            "label_schema_sha256": sha256_file(cfg["paths"]["label_schema"]),
            "test_file": cfg["paths"]["test_file"],
            "test_file_sha256": sha256_file(cfg["paths"]["test_file"]),
        },
        "n_test_samples": len(samples),
        "labels": labels,
        "class_distribution": {c: int(class_dist.get(c, 0)) for c in labels},
        "source_distribution": dict(sorted(source_dist.items())),
        "source_x_class": {src: {c: int(cnt.get(c, 0)) for c in labels} for src, cnt in sorted(source_class.items())},
        "answer_letter_distribution": {l: int(answer_dist.get(l, 0)) for l in sorted({s["target"]["answer"] for s in samples})},
        "option_order_patterns": {"_".join(k): int(v) for k, v in option_order_count.items()},
        "validation": validation,
    }


def evaluate(cfg: dict) -> Path:
    exp_dir = create_experiment_dir(cfg)
    setup_logging(exp_dir)
    logger.info("experiment dir: %s", exp_dir)

    schema = load_label_schema(cfg)
    labels = schema["_class_codes"]
    media_root = resolve_media_root(cfg)
    samples = load_samples(cfg, limit=cfg.get("_limit"))
    logger.info("loaded samples=%d, media_root=%s, labels=%d", len(samples), media_root, len(labels))

    # ---- 配置/环境/模型/数据快照 ----
    config_snapshot = copy.deepcopy(cfg)
    config_snapshot["resolved"] = {
        "media_root": str(media_root),
        "experiment_dir": str(exp_dir),
        "cli_overrides": cfg.get("_cli_overrides", {}),
    }
    config_snapshot["code_version"] = code_version_snapshot()
    config_snapshot["evaluated_at"] = datetime.now().astimezone().isoformat()
    with open(exp_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(config_snapshot, f, allow_unicode=True, sort_keys=False)

    env_info = collect_environment_info()
    env_info["nvidia_smi"] = nvidia_smi_summary()
    write_json(exp_dir / "environment.json", env_info)

    model_info = collect_model_info(cfg)
    write_json(exp_dir / "model_info.json", model_info)

    validation = validate_samples(samples, schema, media_root)
    if validation["n_errors"] > 0:
        logger.warning("data validation errors=%d: %s", validation["n_errors"], validation["errors_preview"])
        if validation["n_images_missing"] > 0:
            raise RuntimeError(f"{validation['n_images_missing']} 张图像不可访问，终止评估")
    dataset_info = build_dataset_info(cfg, samples, schema, validation)
    write_json(exp_dir / "dataset_info.json", dataset_info)

    # ---- 推理 ----
    logger.info("building vLLM engine: model=%s lora=%s", cfg["paths"]["model_path"], cfg["paths"].get("lora_path"))
    llm, lora_request = build_vllm_engine(cfg)
    from inference import run_inference

    inf_result = run_inference(llm, lora_request, samples, media_root, cfg, logger=logger)
    raw_outputs = inf_result["raw_outputs"]
    inference_times = inf_result["inference_times"]

    # ---- 解析 + 逐样本记录 ----
    records = []
    for s, raw, t in zip(samples, raw_outputs, inference_times):
        parsed = parse_answer(raw, s, schema)
        gt_cls = s["target"]["class_code"]
        gt_ans = s["target"]["answer"]
        pred_cls = parsed["predicted_class"]
        is_correct = parsed["parse_status"] == "ok" and pred_cls == gt_cls
        rec = {
            "sample_id": s["sample_id"],
            "image_path": s["input"]["image"][0],
            "image_abs_path": str(image_abs_path(s, media_root)),
            "source_dataset": s["source_dataset"],
            "question": s["question"],
            "options": s["options"],
            "option_order": s["option_order"],
            "ground_truth_answer": gt_ans,
            "ground_truth_class": gt_cls,
            "raw_model_output": raw,
            "predicted_answer": parsed["predicted_answer"],
            "predicted_class": pred_cls,
            "is_correct": bool(is_correct),
            "parse_status": parsed["parse_status"],
            "parse_detail": parsed["parse_detail"],
            "error_type": None,
            "inference_time": float(t),
        }
        if not is_correct:
            rec["error_type"] = determine_error_type(rec)
        records.append(rec)

    write_jsonl(exp_dir / "predictions.jsonl", records)

    # ---- 指标 ----
    y_true = [r["ground_truth_class"] for r in records]
    y_pred = [r["predicted_class"] for r in records]
    metrics = compute_metrics(y_true, y_pred, labels)
    parse_stats = {
        "n_total": len(records),
        "n_parsed_ok": sum(1 for r in records if r["parse_status"] == "ok"),
        "n_parse_failed": sum(1 for r in records if r["parse_status"] != "ok"),
        "n_valid_predictions": sum(1 for r in records if r["predicted_class"] is not None),
        "n_correct": sum(1 for r in records if r["is_correct"]),
        "n_wrong_classification": sum(1 for r in records if r["error_type"] == "wrong_classification"),
        "parse_status_counts": dict(collections.Counter(r["parse_status"] for r in records)),
        "parse_failure_note": (
            "解析失败样本不丢弃，以哨兵标签计入预测参与 metrics 计算，指标分母为完整测试集样本数"
        ),
    }
    metrics["parse_stats"] = parse_stats
    metrics["metric_definition"] = {
        "labels": "固定 10 类 label_schema.class_codes_ordered，所有实验口径一致",
        "macro_f1": "sklearn f1_score(average='macro', labels=固定10类, zero_division=0)",
        "weighted_f1": "sklearn f1_score(average='weighted', labels=固定10类, zero_division=0)",
        "accuracy": "sklearn accuracy_score，解析失败记为错误",
        "macro_recall": "sklearn recall_score(average='macro', labels=固定10类, zero_division=0)",
    }
    write_json(exp_dir / "metrics.json", metrics)
    write_json(exp_dir / "classification_report.json", classification_report(metrics))
    write_json(exp_dir / "source_metrics.json", compute_source_metrics(records, labels))

    save_confusion_matrix_csv(metrics["confusion_matrix"], labels, exp_dir / "confusion_matrix.csv")
    plot_confusion_matrix_png(
        metrics["confusion_matrix"],
        labels,
        exp_dir / "confusion_matrix.png",
        title=f"T1 confusion matrix | {exp_dir.name}",
    )
    save_per_class_metrics_csv(metrics, exp_dir / "per_class_metrics.csv")

    # ---- Badcase ----
    badcases = [build_badcase_record(r) for r in records if not r["is_correct"]]
    write_jsonl(exp_dir / "badcases.jsonl", badcases)
    badcase_summary = build_badcase_summary(badcases, labels)
    write_json(exp_dir / "badcase_summary.json", badcase_summary)

    # ---- 推理摘要 ----
    inference_summary = {
        "experiment_dir": str(exp_dir),
        "model_path": cfg["paths"]["model_path"],
        "lora_path": cfg["paths"].get("lora_path"),
        "n_samples": len(samples),
        "parse_stats": parse_stats,
        "badcase_counts": badcase_summary["by_error_type"],
        "inference": inf_result["summary"],
    }
    write_json(exp_dir / "inference_summary.json", inference_summary)

    # ---- 一致性校验：从 predictions.jsonl 复算 ----
    verify_metrics = recompute_from_records(records, labels)
    verify = verify_consistency(metrics, verify_metrics)
    write_json(exp_dir / "recompute_check.json", verify)

    logger.info(
        "DONE | n=%d | Macro-F1=%.6f | ACC=%.6f | Weighted-F1=%.6f | Macro-Recall=%.6f | parse_ok=%d failed=%d",
        parse_stats["n_total"],
        metrics["macro_f1"],
        metrics["accuracy"],
        metrics["weighted_f1"],
        metrics["macro_recall"],
        parse_stats["n_parsed_ok"],
        parse_stats["n_parse_failed"],
    )
    logger.info("recompute check passed=%s", verify["passed"])
    return exp_dir


def verify_consistency(metrics: dict, recomputed: dict) -> dict:
    keys = ["accuracy", "macro_f1", "weighted_f1", "macro_recall", "macro_precision", "n_correct", "n_samples"]
    diffs = {}
    passed = True
    for k in keys:
        a, b = metrics.get(k), recomputed.get(k)
        same = (a == b) or (isinstance(a, float) and isinstance(b, float) and math.isclose(a, b, rel_tol=0, abs_tol=1e-12))
        if not same:
            passed = False
        diffs[k] = {"saved": a, "recomputed": b, "match": same}
    same_pc = metrics["per_class"] == recomputed["per_class"]
    same_cm = metrics["confusion_matrix"] == recomputed["confusion_matrix"]
    passed = passed and same_pc and same_cm
    return {
        "passed": passed,
        "field_checks": diffs,
        "per_class_match": same_pc,
        "confusion_matrix_match": same_cm,
    }


def recompute_from_dir(exp_dir: Path) -> dict:
    records = load_jsonl(exp_dir / "predictions.jsonl")
    metrics = json.loads((exp_dir / "metrics.json").read_text(encoding="utf-8"))
    labels = metrics["labels"]
    recomputed = recompute_from_records(records, labels)
    verify = verify_consistency(metrics, recomputed)
    # 与 classification_report.json 交叉校验
    report = json.loads((exp_dir / "classification_report.json").read_text(encoding="utf-8"))
    verify["classification_report_per_class_match"] = report["per_class"] == recomputed["per_class"]
    verify["passed"] = verify["passed"] and verify["classification_report_per_class_match"]
    write_json(exp_dir / "recompute_check.json", verify)
    return verify


def main():
    parser = argparse.ArgumentParser(description="T1 评估主入口（vLLM 多模态推理）")
    parser.add_argument("--config", default=None, help="评估配置 YAML")
    parser.add_argument("--model-path", default=None, help="覆盖 paths.model_path")
    parser.add_argument("--lora-path", default=None, help="覆盖 paths.lora_path（vLLM LoRA adapter 目录）")
    parser.add_argument("--experiment-group", default=None, help="覆盖 experiment.group")
    parser.add_argument("--experiment-name", default=None, help="覆盖 experiment.name")
    parser.add_argument("--experiment-id", default=None, help="覆盖 experiment.experiment_id")
    parser.add_argument("--limit", type=int, default=None, help="仅评估前 N 条（冒烟测试用，非正式评估）")
    parser.add_argument("--recompute-from", default=None, help="从已有实验目录的 predictions.jsonl 复算并校验指标")
    args = parser.parse_args()

    if args.recompute_from:
        verify = recompute_from_dir(Path(args.recompute_from))
        print(json.dumps(verify, ensure_ascii=False, indent=2))
        sys.exit(0 if verify["passed"] else 1)

    if not args.config:
        parser.error("需要 --config 或 --recompute-from")
    cfg = load_config(args.config)
    overrides = {}
    if args.model_path:
        cfg["paths"]["model_path"] = args.model_path
        overrides["model_path"] = args.model_path
    if args.lora_path is not None:
        cfg["paths"]["lora_path"] = args.lora_path or None
        overrides["lora_path"] = args.lora_path
    if args.experiment_group:
        cfg["experiment"]["group"] = args.experiment_group
        overrides["experiment_group"] = args.experiment_group
    if args.experiment_name:
        cfg["experiment"]["name"] = args.experiment_name
        overrides["experiment_name"] = args.experiment_name
    if args.experiment_id:
        cfg["experiment"]["experiment_id"] = args.experiment_id
        overrides["experiment_id"] = args.experiment_id
    if args.limit:
        cfg["_limit"] = args.limit
        overrides["limit"] = args.limit
    cfg["_cli_overrides"] = overrides

    evaluate(cfg)


if __name__ == "__main__":
    main()
