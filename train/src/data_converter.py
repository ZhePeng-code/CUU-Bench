# -*- coding: utf-8 -*-
"""T1 数据集 -> LLaMAFactory ShareGPT 多模态格式转换。

- 只转换 train / val；test 严格禁止进入训练流程（显式拒绝）。
- 不修改原始数据集；输出到独立目录 train/experiments/data。
- 图像引用保留原始相对路径（相对 T1_MEDIA_ROOT），由 LLaMAFactory media_dir 解析。
- 用户提示词与 Evaluate 模块完全一致：固定 question + 按样本 option_order 列出全部选项。
- 监督目标为正确选项字母（target.answer），不输出医学解释或类别名称。

用法:
  python train/src/data_converter.py \
      --original-dir tasks/T1_VIEW_CLASSIFICATION/data \
      --label-schema tasks/T1_VIEW_CLASSIFICATION/metadata/label_schema.json \
      --out-dir train/experiments/data
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from datetime import datetime
from pathlib import Path

ALLOWED_SPLITS = ("train", "val")
FORBIDDEN_SPLITS = ("test",)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_prompt(sample: dict) -> str:
    """与 evaluate/src/data_loader.py::build_prompt 保持完全一致的提示词模板。"""
    options = sample["options"]
    order = sample.get("option_order") or sorted(options.keys())
    option_lines = "\n".join(f"{letter}. {options[letter]}" for letter in order)
    return sample["question"] + "\n\n" + option_lines


def convert_sample(sample: dict) -> dict:
    images = sample["input"]["image"]
    if isinstance(images, str):
        images = [images]
    if len(images) != 1:
        raise ValueError(f"{sample['sample_id']}: 期望单图，实际 {len(images)}")
    prompt = build_prompt(sample)
    answer = sample["target"]["answer"]
    if not isinstance(answer, str) or len(answer) != 1 or answer not in sample["options"]:
        raise ValueError(f"{sample['sample_id']}: 非法 target.answer={answer!r}")
    return {
        "sample_id": sample["sample_id"],
        "messages": [
            {"role": "user", "content": "<image>" + prompt},
            {"role": "assistant", "content": answer},
        ],
        "images": [images[0]],
    }


def build_dataset_info() -> dict:
    def entry(file_name: str) -> dict:
        return {
            "file_name": file_name,
            "formatting": "sharegpt",
            "columns": {"messages": "messages", "images": "images"},
            "tags": {
                "role_tag": "role",
                "content_tag": "content",
                "user_tag": "user",
                "assistant_tag": "assistant",
            },
        }

    return {
        "t1_view_train": entry("train.jsonl"),
        "t1_view_val": entry("val.jsonl"),
    }


def convert_splits(
    original_dir: Path,
    out_dir: Path,
    splits: tuple[str, ...] = ALLOWED_SPLITS,
    limit_train: int | None = None,
    limit_val: int | None = None,
    label_schema: Path | None = None,
) -> dict:
    for sp in splits:
        if sp in FORBIDDEN_SPLITS:
            raise ValueError(f"禁止将 {sp} split 转换为训练/验证数据（测试集只能用于最终评估）")
        if sp not in ALLOWED_SPLITS:
            raise ValueError(f"不支持的 split: {sp}")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "created_at": datetime.now().astimezone().isoformat(),
        "original_dir": str(original_dir),
        "out_dir": str(out_dir),
        "splits": {},
        "prompt_template": "question + '\\n\\n' + '\\n'.join(f'{letter}. {options[letter]}' for letter in option_order)",
        "label_source": "target.answer（正确选项字母 A-J）",
    }
    if label_schema and label_schema.exists():
        manifest["label_schema_sha256"] = sha256_file(label_schema)

    for sp in splits:
        src = original_dir / f"{sp}.jsonl"
        if not src.exists():
            raise FileNotFoundError(src)
        samples = load_jsonl(src)
        limit = limit_train if sp == "train" else limit_val
        if limit is not None:
            samples = samples[:limit]
        records = [convert_sample(s) for s in samples]
        dst = out_dir / f"{sp}.jsonl"
        with open(dst, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        manifest["splits"][sp] = {
            "n_samples": len(records),
            "source_file": str(src),
            "source_sha256": sha256_file(src),
            "converted_file": str(dst),
            "converted_sha256": sha256_file(dst),
            "answer_distribution": dict(sorted(collections.Counter(r["messages"][1]["content"] for r in records).items())),
            "n_unique_images": len({r["images"][0] for r in records}),
        }

    dataset_info = build_dataset_info()
    with open(out_dir / "dataset_info.json", "w", encoding="utf-8") as f:
        json.dump(dataset_info, f, ensure_ascii=False, indent=2)
    with open(out_dir / "conversion_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


def main():
    parser = argparse.ArgumentParser(description="T1 -> LLaMAFactory ShareGPT 多模态数据转换")
    parser.add_argument("--original-dir", default="tasks/T1_VIEW_CLASSIFICATION/data")
    parser.add_argument("--label-schema", default="tasks/T1_VIEW_CLASSIFICATION/metadata/label_schema.json")
    parser.add_argument("--out-dir", default="train/experiments/data")
    parser.add_argument("--splits", default="train,val")
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--limit-val", type=int, default=None)
    args = parser.parse_args()

    manifest = convert_splits(
        Path(args.original_dir),
        Path(args.out_dir),
        splits=tuple(s.strip() for s in args.splits.split(",") if s.strip()),
        limit_train=args.limit_train,
        limit_val=args.limit_val,
        label_schema=Path(args.label_schema),
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
