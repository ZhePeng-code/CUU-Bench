# -*- coding: utf-8 -*-
"""模型加载（vLLM）与环境/模型信息采集。"""
from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return None


def collect_environment_info() -> dict:
    info = {
        "timestamp": datetime.now().astimezone().isoformat(),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "packages": {
            "torch": _pkg_version("torch"),
            "transformers": _pkg_version("transformers"),
            "vllm": _pkg_version("vllm"),
            "llamafactory": _pkg_version("llamafactory"),
            "peft": _pkg_version("peft"),
            "accelerate": _pkg_version("accelerate"),
            "scikit-learn": _pkg_version("scikit-learn"),
            "numpy": _pkg_version("numpy"),
            "Pillow": _pkg_version("Pillow"),
        },
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpus": [],
    }
    try:
        import torch

        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                info["gpus"].append(
                    {
                        "index": i,
                        "name": props.name,
                        "total_memory_gb": round(props.total_memory / (1024**3), 2),
                        "capability": f"{props.major}.{props.minor}",
                    }
                )
    except Exception as e:  # pragma: no cover
        info["cuda_error"] = repr(e)
    return info


def _count_safetensors_params(model_dir: Path) -> int | None:
    try:
        from safetensors import safe_open

        total = 0
        for sf in sorted(model_dir.glob("*.safetensors")):
            with safe_open(str(sf), framework="pt") as f:
                for key in f.keys():
                    shape = f.get_slice(key).get_shape()
                    n = 1
                    for d in shape:
                        n *= d
                    total += n
        return total
    except Exception:
        return None


def collect_model_info(cfg: dict) -> dict:
    model_path = Path(cfg["paths"]["model_path"])
    if not model_path.exists():
        raise FileNotFoundError(f"模型目录不存在: {model_path}")
    config = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    files = sorted(p.name for p in model_path.iterdir() if p.is_file())
    info = {
        "model_path": str(model_path),
        "lora_path": cfg["paths"].get("lora_path"),
        "model_name": model_path.name,
        "architectures": config.get("architectures"),
        "model_type": config.get("model_type"),
        "torch_dtype": config.get("dtype") or config.get("torch_dtype"),
        "text_config": {
            k: config.get("text_config", {}).get(k)
            for k in ("model_type", "hidden_size", "num_hidden_layers", "vocab_size", "num_attention_heads")
        },
        "vision_config": {
            k: config.get("vision_config", {}).get(k)
            for k in ("model_type", "depth", "hidden_size", "patch_size", "spatial_merge_size")
        },
        "parameter_count": _count_safetensors_params(model_path),
        "config": config,
        "model_files": files,
        "has_tokenizer": (model_path / "tokenizer.json").exists() or (model_path / "tokenizer_config.json").exists(),
        "has_processor": (model_path / "preprocessor_config.json").exists(),
        "has_chat_template": (model_path / "chat_template.jinja").exists(),
        "load_backend": "vllm",
        "adapter_loaded": bool(cfg["paths"].get("lora_path")),
    }
    return info


def build_vllm_engine(cfg: dict):
    """按配置构建 vLLM 离线推理引擎，返回 (llm, lora_request)。"""
    from vllm import LLM, SamplingParams  # noqa: F401

    inf = cfg["inference"]
    model_path = cfg["paths"]["model_path"]
    lora_path = cfg["paths"].get("lora_path")
    kwargs = dict(
        model=model_path,
        dtype=inf.get("dtype", "bfloat16"),
        tensor_parallel_size=int(inf.get("tensor_parallel_size", 1)),
        gpu_memory_utilization=float(inf.get("gpu_memory_utilization", 0.75)),
        max_model_len=int(inf.get("max_model_len", 8192)),
        seed=int(inf.get("seed", 0)),
        limit_mm_per_prompt={"image": 1},
        allowed_local_media_path=str(inf.get("allowed_local_media_path", "/")),
        trust_remote_code=True,
    )
    if lora_path:
        kwargs["enable_lora"] = True
        kwargs["max_lora_rank"] = int(inf.get("max_lora_rank", 64))
    llm = LLM(**kwargs)
    lora_request = None
    if lora_path:
        from vllm.lora.request import LoRARequest

        lora_request = LoRARequest("t1_adapter", 1, str(lora_path))
    return llm, lora_request


def nvidia_smi_summary() -> str:
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu", "--format=csv"],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
    except Exception as e:
        return f"nvidia-smi failed: {e}"
