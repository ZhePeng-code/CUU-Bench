# -*- coding: utf-8 -*-
"""转换后训练数据校验：与原始 T1 JSONL 逐样本核对数量、图片引用、标签与选项映射。

用法:
  python train/src/dataset_check.py \
      --original-dir tasks/T1_VIEW_CLASSIFICATION/data \
      --converted-dir train/experiments/data \
      --media-root derived_media/T1_VIEW_CLASSIFICATION \
      --label-schema tasks/T1_VIEW_CLASSIFICATION/metadata/label_schema.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def build_prompt(sample: dict) -> str:
    options = sample["options"]
    order = sample.get("option_order") or sorted(options.keys())
    return sample["question"] + "\n\n" + "\n".join(f"{letter}. {options[letter]}" for letter in order)


def check_split(original: list[dict], converted: list[dict], media_root: Path, valid_codes: set[str]) -> dict:
    errors = []
    if len(original) != len(converted):
        errors.append(f"样本数量不一致: original={len(original)} converted={len(converted)}")
    n = min(len(original), len(converted))
    missing_images = 0
    label_mismatch = 0
    image_mismatch = 0
    prompt_mismatch = 0
    mapping_mismatch = 0
    for i in range(n):
        o = original[i]
        c = converted[i]
        sid = o["sample_id"]
        if c.get("sample_id") != sid:
            errors.append(f"#{i} sample_id 不一致: {c.get('sample_id')} vs {sid}")
            continue
        msgs = c.get("messages", [])
        if len(msgs) != 2 or msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
            errors.append(f"{sid}: messages 结构非法")
            continue
        expected_img = o["input"]["image"][0] if isinstance(o["input"]["image"], list) else o["input"]["image"]
        if c.get("images") != [expected_img]:
            image_mismatch += 1
            errors.append(f"{sid}: images 引用不一致: {c.get('images')} vs {expected_img}")
        if not (media_root / expected_img).exists():
            missing_images += 1
            errors.append(f"{sid}: 图像不可访问 {media_root / expected_img}")
        if msgs[1].get("content") != o["target"]["answer"]:
            label_mismatch += 1
            errors.append(f"{sid}: assistant 标签不一致: {msgs[1].get('content')!r} vs {o['target']['answer']!r}")
        expected_user = "<image>" + build_prompt(o)
        if msgs[0].get("content") != expected_user:
            prompt_mismatch += 1
            errors.append(f"{sid}: user prompt 与原始 question/options/option_order 不一致")
        # 选项映射校验：正确答案字母 -> 选项文本 -> 类别代码必须等于 target.class_code
        ans = o["target"]["answer"]
        opt_text = o["options"].get(ans, "")
        if o["target"]["class_code"] not in valid_codes or o["target"]["class_code"] not in opt_text:
            mapping_mismatch += 1
            errors.append(f"{sid}: 选项映射异常 answer={ans} option={opt_text} class={o['target']['class_code']}")
        if msgs[1].get("content") != ans:
            label_mismatch += 1
    return {
        "n_original": len(original),
        "n_converted": len(converted),
        "n_checked": n,
        "image_mismatch": image_mismatch,
        "missing_images": missing_images,
        "label_mismatch": label_mismatch,
        "prompt_mismatch": prompt_mismatch,
        "option_mapping_mismatch": mapping_mismatch,
        "n_errors": len(errors),
        "errors_preview": errors[:20],
        "passed": len(errors) == 0,
    }


def main():
    parser = argparse.ArgumentParser(description="T1 转换后训练数据校验")
    parser.add_argument("--original-dir", default="tasks/T1_VIEW_CLASSIFICATION/data")
    parser.add_argument("--converted-dir", default="train/experiments/data")
    parser.add_argument("--media-root", default="derived_media/T1_VIEW_CLASSIFICATION")
    parser.add_argument("--label-schema", default="tasks/T1_VIEW_CLASSIFICATION/metadata/label_schema.json")
    parser.add_argument("--splits", default="train,val")
    parser.add_argument("--report", default=None)
    args = parser.parse_args()

    schema = json.loads(Path(args.label_schema).read_text(encoding="utf-8"))
    valid_codes = set(schema.get("class_codes_ordered") or [c["code"] for c in schema["classes"]])
    original_dir = Path(args.original_dir)
    converted_dir = Path(args.converted_dir)
    media_root = Path(args.media_root)

    # 硬约束：转换目录中不得出现 test.jsonl
    report = {"splits": {}, "test_split_excluded": not (converted_dir / "test.jsonl").exists()}
    all_passed = report["test_split_excluded"]
    for sp in [s.strip() for s in args.splits.split(",") if s.strip()]:
        orig = load_jsonl(original_dir / f"{sp}.jsonl")
        conv = load_jsonl(converted_dir / f"{sp}.jsonl")
        res = check_split(orig, conv, media_root, valid_codes)
        report["splits"][sp] = res
        all_passed = all_passed and res["passed"]
    report["passed"] = all_passed
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
