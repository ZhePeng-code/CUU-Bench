# -*- coding: utf-8 -*-
"""训练实验辅助：实验目录、配置归档、环境快照、checkpoint 重载校验。"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

import yaml


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return None


def collect_train_env() -> dict:
    info = {
        "timestamp": datetime.now().astimezone().isoformat(),
        "hostname": platform.node(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "packages": {
            "torch": pkg_version("torch"),
            "transformers": pkg_version("transformers"),
            "llamafactory": pkg_version("llamafactory"),
            "peft": pkg_version("peft"),
            "accelerate": pkg_version("accelerate"),
            "datasets": pkg_version("datasets"),
        },
    }
    try:
        import torch

        info["cuda_version"] = torch.version.cuda
        info["gpus"] = [
            {"index": i, "name": torch.cuda.get_device_properties(i).name,
             "total_memory_gb": round(torch.cuda.get_device_properties(i).total_memory / 1024**3, 2)}
            for i in range(torch.cuda.device_count())
        ] if torch.cuda.is_available() else []
    except Exception as e:
        info["torch_error"] = repr(e)
    return info


def create_run_dir(base_dir: Path, run_name: str) -> Path:
    base_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{run_name}"
    run_dir = base_dir / run_id
    idx = 2
    while run_dir.exists():
        run_dir = base_dir / f"{run_id}_{idx}"
        idx += 1
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def archive_config(config: dict, run_dir: Path, name: str = "config_archive.yaml") -> Path:
    path = run_dir / name
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, allow_unicode=True, sort_keys=False)
    return path


def collect_model_summary(model_path: str, output_dir: str, finetuning_type: str) -> dict:
    """训练结束后保存最终模型信息。"""
    out = Path(output_dir)
    info = {
        "base_model_path": model_path,
        "output_dir": str(out),
        "finetuning_type": finetuning_type,
        "timestamp": datetime.now().astimezone().isoformat(),
        "saved_files": [],
        "has_adapter_config": (out / "adapter_config.json").exists(),
        "has_adapter_weights": (out / "adapter_model.safetensors").exists() or (out / "adapter_model.bin").exists(),
        "has_model_config": (out / "config.json").exists(),
        "has_tokenizer": (out / "tokenizer.json").exists() or (out / "tokenizer_config.json").exists(),
        "has_processor": (out / "preprocessor_config.json").exists(),
    }
    if out.exists():
        info["saved_files"] = sorted(
            p.name for p in out.iterdir() if p.is_file()
        )[:80]
    trainer_state = out / "trainer_state.json"
    if trainer_state.exists():
        state = json.loads(trainer_state.read_text(encoding="utf-8"))
        info["trainer_state_summary"] = {
            "global_step": state.get("global_step"),
            "epoch": state.get("epoch"),
            "best_metric": state.get("best_metric"),
            "best_model_checkpoint": state.get("best_model_checkpoint"),
            "log_history_tail": state.get("log_history", [])[-10:],
        }
    return info


def verify_checkpoint_reload(output_dir: str, finetuning_type: str, base_model_path: str) -> dict:
    """加载保存后的模型/Adapter 并执行一次前向，确认可重新加载。"""
    import torch
    from transformers import AutoProcessor

    result = {"passed": False, "finetuning_type": finetuning_type, "output_dir": output_dir}
    try:
        processor = AutoProcessor.from_pretrained(output_dir if finetuning_type == "full" else base_model_path)
        result["processor_loaded"] = True
        if finetuning_type == "lora":
            from peft import PeftModel
            from transformers import AutoModelForImageTextToText

            base = AutoModelForImageTextToText.from_pretrained(
                base_model_path, torch_dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True
            )
            model = PeftModel.from_pretrained(base, output_dir)
            result["loaded_class"] = type(model).__name__
        else:
            from transformers import AutoModelForImageTextToText

            model = AutoModelForImageTextToText.from_pretrained(
                output_dir, torch_dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True
            )
            result["loaded_class"] = type(model).__name__
        model.eval()
        # 仅做一次极小的前向，验证权重可用（不涉及数据标签）
        input_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
        with torch.no_grad():
            out = model(input_ids=input_ids)
        result["forward_logits_shape"] = list(out.logits.shape)
        result["passed"] = True
    except Exception as e:
        result["error"] = repr(e)
    return result
