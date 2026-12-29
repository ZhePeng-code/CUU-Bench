# -*- coding: utf-8 -*-
"""LLaMAFactory 训练启动器：配置校验、归档、日志、实验信息与重载校验。

用法:
  # 校验配置可被 LLaMAFactory 正确解析（不加载模型、不训练）
  python train/src/train_launcher.py --config train/config/sft_lora.yaml --dry-run

  # 正式训练（由 scripts/train_full.sh / train_lora.sh 调用）
  python train/src/train_launcher.py --config train/config/sft_full.yaml

  # 极小规模冒烟测试（2 step + 8/4 样本 + 保存后重载校验）
  python train/src/train_launcher.py --config train/config/sft_lora.yaml --smoke

约束：
- 本阶段只执行 dry-run 与冒烟测试，不启动正式训练。
- output_dir 固定配置 + overwrite_output_dir: false，中断后重跑自动从最近 checkpoint 恢复。
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from data_converter import convert_splits  # noqa: E402
from experiment_utils import (  # noqa: E402
    archive_config,
    collect_model_summary,
    collect_train_env,
    create_run_dir,
    sha256_file,
    verify_checkpoint_reload,
    write_json,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REQUIRED_KEYS = [
    "model_name_or_path",
    "stage",
    "finetuning_type",
    "dataset",
    "eval_dataset",
    "template",
    "cutoff_len",
    "learning_rate",
    "num_train_epochs",
    "per_device_train_batch_size",
    "gradient_accumulation_steps",
    "lr_scheduler_type",
    "warmup_ratio",
    "logging_steps",
    "save_steps",
    "eval_steps",
    "save_total_limit",
    "gradient_checkpointing",
    "output_dir",
    "seed",
]


def load_config(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if "bf16" not in cfg and "fp16" not in cfg:
        raise ValueError("配置必须明确 bf16 或 fp16")
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise ValueError(f"配置缺少必需字段: {missing}")
    return cfg


def resolve_relative(cfg: dict, keys: list[str]) -> dict:
    """将相对项目根目录的路径字段转为绝对路径（用于启动 LLaMAFactory）。"""
    out = copy.deepcopy(cfg)
    for k in keys:
        v = out.get(k)
        if isinstance(v, str) and v and not os.path.isabs(v):
            out[k] = str((PROJECT_ROOT / v).resolve())
    return out


def apply_sets(cfg: dict, sets: list[str]) -> dict:
    out = copy.deepcopy(cfg)
    for item in sets:
        if "=" not in item:
            raise ValueError(f"--set 需要 key=value 形式: {item}")
        k, v = item.split("=", 1)
        try:
            parsed = yaml.safe_load(v)
        except Exception:
            parsed = v
        out[k.strip()] = parsed
    return out


def validate_dry_run(cfg: dict) -> dict:
    """使用 LLaMAFactory 的 HfArgumentParser 校验配置键与类型均可被解析。"""
    from llamafactory.hparams.parser import _TRAIN_ARGS
    from transformers import HfArgumentParser

    parser = HfArgumentParser(_TRAIN_ARGS)
    parsed = parser.parse_dict(cfg, allow_extra_keys=False)
    model_args, data_args, training_args, finetuning_args, generating_args = parsed

    # 路径与数据存在性检查
    model_path = Path(cfg["model_name_or_path"])
    if not model_path.exists():
        raise FileNotFoundError(f"model_name_or_path 不存在: {model_path}")
    dataset_dir = Path(cfg.get("dataset_dir", "data"))
    info_path = dataset_dir / "dataset_info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"dataset_info.json 不存在: {info_path}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    for ds in [d.strip() for d in str(cfg["dataset"]).split(",") if d.strip()]:
        if ds not in info:
            raise KeyError(f"dataset {ds} 未在 {info_path} 中定义")
        f = dataset_dir / info[ds]["file_name"]
        if not f.exists():
            raise FileNotFoundError(f"数据集文件不存在: {f}")
    for ds in [d.strip() for d in str(cfg.get("eval_dataset", "")).split(",") if d.strip()]:
        if ds not in info:
            raise KeyError(f"eval_dataset {ds} 未在 {info_path} 中定义")
        f = dataset_dir / info[ds]["file_name"]
        if not f.exists():
            raise FileNotFoundError(f"验证集文件不存在: {f}")
    media_dir = Path(cfg.get("media_dir", dataset_dir))
    if not media_dir.exists():
        raise FileNotFoundError(f"media_dir 不存在: {media_dir}")

    return {
        "model_name_or_path": model_args.model_name_or_path,
        "stage": finetuning_args.stage,
        "finetuning_type": finetuning_args.finetuning_type,
        "dataset": data_args.dataset,
        "eval_dataset": data_args.eval_dataset,
        "template": data_args.template,
        "cutoff_len": data_args.cutoff_len,
        "learning_rate": training_args.learning_rate,
        "num_train_epochs": training_args.num_train_epochs,
        "per_device_train_batch_size": training_args.per_device_train_batch_size,
        "gradient_accumulation_steps": training_args.gradient_accumulation_steps,
        "lr_scheduler_type": training_args.lr_scheduler_type,
        "warmup_ratio": training_args.warmup_ratio,
        "logging_steps": training_args.logging_steps,
        "save_steps": training_args.save_steps,
        "eval_steps": training_args.eval_steps,
        "save_total_limit": training_args.save_total_limit,
        "bf16": training_args.bf16,
        "fp16": training_args.fp16,
        "gradient_checkpointing": getattr(training_args, "gradient_checkpointing", None),
        "output_dir": training_args.output_dir,
        "seed": training_args.seed,
        "lora_rank": getattr(finetuning_args, "lora_rank", None) if finetuning_args.finetuning_type == "lora" else None,
        "lora_target": getattr(finetuning_args, "lora_target", None) if finetuning_args.finetuning_type == "lora" else None,
        "freeze_vision_tower": finetuning_args.freeze_vision_tower,
        "freeze_multi_modal_projector": finetuning_args.freeze_multi_modal_projector,
        "load_best_model_at_end": training_args.load_best_model_at_end,
        "metric_for_best_model": training_args.metric_for_best_model,
        "resume_from_checkpoint": training_args.resume_from_checkpoint,
    }


def run_training(cfg: dict, run_dir: Path, log_path: Path) -> int:
    yaml_path = archive_config(cfg, run_dir, "resolved_config.yaml")
    env = dict(os.environ)
    env.setdefault("FORCE_TORCHRUN", "1")  # LLaMAFactory 0.9.6 要求分布式入口启动（单卡也走 torchrun）
    cli = shutil_which("llamafactory-cli")
    cmd = [cli, "train", str(yaml_path)]
    with open(log_path, "w", encoding="utf-8") as logf:
        logf.write(f"CMD: {' '.join(cmd)}\n")
        logf.flush()
        proc = subprocess.Popen(
            cmd, cwd=str(PROJECT_ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
        )
        for line in proc.stdout:
            sys.stdout.write(line)
            logf.write(line)
            logf.flush()
        proc.wait()
    return proc.returncode


def shutil_which(name: str) -> str:
    import shutil

    path = shutil.which(name)
    if not path:
        raise FileNotFoundError(f"未找到可执行文件: {name}")
    return path


def main():
    parser = argparse.ArgumentParser(description="T1 LLaMAFactory 训练启动器")
    parser.add_argument("--config", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="极小规模冒烟测试（不启动正式训练）")
    parser.add_argument("--set", action="append", default=[], help="覆盖配置 key=value")
    parser.add_argument("--verify-reload", action="store_true", help="训练后验证模型/Adapter 可重新加载")
    parser.add_argument("--smoke-limit-train", type=int, default=8)
    parser.add_argument("--smoke-limit-val", type=int, default=4)
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = (PROJECT_ROOT / config_path).resolve()
    cfg = load_config(config_path)
    cfg = apply_sets(cfg, args.set)

    # 相对路径解析（模型路径保持原样；输出/数据/媒体目录按项目根解析）
    cfg = resolve_relative(cfg, ["dataset_dir", "media_dir", "output_dir", "logging_dir"])

    if args.dry_run:
        summary = validate_dry_run(cfg)
        print(json.dumps({"dry_run": "PASS", "config": str(config_path), "parsed": summary}, ensure_ascii=False, indent=2))
        return

    if args.smoke:
        smoke_root = PROJECT_ROOT / "train" / "experiments" / "smoke"
        smoke_data = smoke_root / "data"
        manifest = convert_splits(
            PROJECT_ROOT / "tasks" / "T1_VIEW_CLASSIFICATION" / "data",
            smoke_data,
            splits=("train", "val"),
            limit_train=args.smoke_limit_train,
            limit_val=args.smoke_limit_val,
        )
        print("smoke data converted:", json.dumps(manifest["splits"], ensure_ascii=False))
        run_dir = create_run_dir(smoke_root, f"smoke_{cfg['finetuning_type']}")
        cfg["dataset_dir"] = str(smoke_data)
        cfg["output_dir"] = str(run_dir / "output")
        cfg["overwrite_output_dir"] = True
        cfg.update(
            {
                "max_steps": 2,
                "save_steps": 2,
                "eval_steps": 2,
                "eval_strategy": "steps",
                "save_strategy": "steps",
                "logging_steps": 1,
                "per_device_train_batch_size": 1,
                "per_device_eval_batch_size": 1,
                "gradient_accumulation_steps": 1,
                "cutoff_len": 1024,
                "warmup_ratio": 0.0,
                "save_total_limit": 1,
                "load_best_model_at_end": True,
                "plot_loss": False,
                "report_to": "none",
            }
        )
        cfg = apply_sets(cfg, args.set)
        cfg = resolve_relative(cfg, ["dataset_dir", "media_dir", "output_dir", "logging_dir"])
        args.verify_reload = True
    else:
        archive_base = PROJECT_ROOT / "train" / "experiments" / "archive"
        run_dir = create_run_dir(archive_base, f"{cfg['finetuning_type']}_{Path(config_path).stem}")

    # 记录实验信息（环境、配置、代码版本）
    experiment_info = {
        "started_at": datetime.now().astimezone().isoformat(),
        "config_source": str(config_path),
        "mode": "smoke" if args.smoke else "train",
        "config": cfg,
        "environment": collect_train_env(),
        "code_sha256": {
            str(p.relative_to(PROJECT_ROOT)): sha256_file(p)
            for p in sorted((PROJECT_ROOT / "train" / "src").glob("*.py"))
        },
        "run_dir": str(run_dir),
    }
    archive_config(cfg, run_dir, "config_archive.yaml")
    write_json(run_dir / "experiment_info.json", experiment_info)

    log_path = run_dir / "train.log"
    t0 = time.perf_counter()
    returncode = run_training(cfg, run_dir, log_path)
    elapsed = time.perf_counter() - t0

    output_dir = Path(cfg["output_dir"])
    model_summary = collect_model_summary(cfg["model_name_or_path"], str(output_dir), cfg["finetuning_type"])
    model_summary["training_returncode"] = returncode
    model_summary["training_elapsed_sec"] = elapsed
    model_summary["log_file"] = str(log_path)
    write_json(run_dir / "model_info.json", model_summary)
    if output_dir.exists():
        write_json(output_dir / "model_info.json", model_summary)

    reload_result = None
    if args.verify_reload and returncode == 0:
        reload_result = verify_checkpoint_reload(
            str(output_dir), cfg["finetuning_type"], cfg["model_name_or_path"]
        )
        write_json(run_dir / "reload_check.json", reload_result)
        print("reload check:", json.dumps(reload_result, ensure_ascii=False))

    summary = {
        "returncode": returncode,
        "elapsed_sec": elapsed,
        "run_dir": str(run_dir),
        "output_dir": str(output_dir),
        "log_file": str(log_path),
        "reload_check": reload_result,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    sys.exit(0 if returncode == 0 else returncode)


if __name__ == "__main__":
    main()
