# -*- coding: utf-8 -*-
"""数据与配置加载：读取配置、测试集、标签体系、图片路径解析与提示词构造。

约束：
- 只读原始数据集，不修改、不重新划分。
- 图片路径由 data_roots.yaml 的 T1_MEDIA_ROOT + 样本内相对路径解析，不写死本机路径。
- 提示词只使用样本自身的 question / options / option_order，绝不使用 target 标签。
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import yaml

CODE_RE = re.compile(r"[（(]([A-Z0-9_]+)[）)]\s*$")


def get_project_root() -> Path:
    """项目根目录：evaluate/src/data_loader.py -> parents[2]."""
    return Path(__file__).resolve().parents[2]


def load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve_path(path_str: str, project_root: Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (project_root / p)


def load_config(config_path: str | Path) -> dict:
    """加载评估配置并解析为绝对路径。"""
    config_path = Path(config_path).resolve()
    project_root = get_project_root()
    cfg = load_yaml(config_path)
    cfg["_config_path"] = str(config_path)
    cfg["_project_root"] = str(project_root)

    paths = cfg.setdefault("paths", {})
    for key in (
        "data_roots_config",
        "task_dir",
        "test_file",
        "label_schema",
        "dataset_info",
    ):
        if paths.get(key):
            paths[key] = str(resolve_path(paths[key], project_root))

    exp = cfg.setdefault("experiment", {})
    exp["results_root"] = str(resolve_path(exp.get("results_root", "evaluate/results"), project_root))
    return cfg


def resolve_media_root(cfg: dict) -> Path:
    """解析媒体根目录：优先 paths.media_root（显式覆盖），否则读取 data_roots.yaml profile。"""
    paths = cfg["paths"]
    if paths.get("media_root"):
        return resolve_path(paths["media_root"], Path(cfg["_project_root"]))

    roots_cfg = load_yaml(Path(paths["data_roots_config"]))
    profile = paths.get("profile") or roots_cfg.get("active_profile")
    media_root_key = paths.get("media_root_key", "T1_MEDIA_ROOT")
    try:
        media_root = roots_cfg["profiles"][profile][media_root_key]
    except KeyError as e:
        raise KeyError(f"data_roots.yaml 缺少 profile={profile} 的 {media_root_key}: {e}")
    if "<CONFIGURE" in str(media_root):
        raise ValueError(f"data_roots.yaml 中 {profile}.{media_root_key} 仍为占位符: {media_root}")
    return Path(media_root)


def load_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{ln} JSON 解析失败: {e}")
    return rows


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_label_schema(cfg: dict) -> dict:
    schema_path = Path(cfg["paths"]["label_schema"])
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    codes = schema.get("class_codes_ordered")
    if not codes:
        codes = [c["code"] for c in schema["classes"] if c.get("included", True)]
    schema["_class_codes"] = list(codes)
    return schema


def load_samples(cfg: dict, limit: int | None = None) -> list[dict]:
    samples = load_jsonl(cfg["paths"]["test_file"])
    if limit is not None:
        samples = samples[:limit]
    return samples


def image_abs_path(sample: dict, media_root: Path) -> Path:
    images = sample["input"]["image"]
    if isinstance(images, str):
        images = [images]
    if len(images) != 1:
        raise ValueError(f"{sample.get('sample_id')}: T1 单图任务期望 1 张图像，实际 {len(images)}")
    return Path(media_root) / images[0]


def build_prompt(sample: dict, cfg: dict) -> str:
    """构造用户文本：固定 question + 按样本 option_order 列出候选选项（不使用任何标签）。"""
    prompt_cfg = cfg.get("inference", {}).get("prompt", {})
    question = sample["question"]
    if not prompt_cfg.get("append_options", True):
        text = question
    else:
        template = prompt_cfg.get("option_line_template", "{letter}. {text}")
        options = sample["options"]
        order = sample.get("option_order") or sorted(options.keys())
        lines = [template.format(letter=letter, text=options[letter]) for letter in order]
        text = question + "\n\n" + "\n".join(lines)
    suffix = prompt_cfg.get("instruction_suffix", "")
    if suffix:
        text = text + "\n\n" + suffix
    return text


def build_messages(sample: dict, image_path: Path, cfg: dict) -> list[dict]:
    """vLLM chat 消息：图像 + 文本。"""
    return [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "file://" + str(image_path)}},
                {"type": "text", "text": build_prompt(sample, cfg)},
            ],
        }
    ]


def option_letter_to_class(sample: dict, letter: str, schema: dict) -> str | None:
    """将选项字母按样本自身 options 映射为统一 class_code；不依赖真实标签。"""
    options = sample.get("options", {})
    opt_text = options.get(letter)
    if not isinstance(opt_text, str):
        return None
    valid_codes = set(schema["_class_codes"])
    m = CODE_RE.search(opt_text)
    if m and m.group(1) in valid_codes:
        return m.group(1)
    # 回退：按 label_schema 的 option_value 精确匹配
    for cls in schema.get("classes", []):
        if cls.get("option_value") == opt_text and cls.get("code") in valid_codes:
            return cls["code"]
    return None
