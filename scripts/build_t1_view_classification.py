# -*- coding: utf-8 -*-
"""T1 VIEW_CLASSIFICATION · Stage 1 构建（EV9V 单 Cine 视频级，官方 split）。

行为：
- 只读 EV9V raw 标签与 Videos.tar 成员清单；不抽取/复制视频。
- 输出 sample JSONL（§6.1 最小字段）、原始标签副本、标准化标签映射、官方 split、审计。
- 全部媒体引用为 "N02_EV9V:Videos.tar::Videos/<name>.mp4"（不含本机绝对路径）。
"""
import collections
import csv
import json
import os
import shutil
import tarfile

from stage1_common import (
    ROOT, load_config, load_registry, source_root, task_dir, write_csv,
    write_json, write_jsonl, write_text,
)

TASK_ID = "VIEW_CLASSIFICATION"
TASK_DIR = "T1_VIEW_CLASSIFICATION"
SOURCE_ID = "N02_EV9V"
SOURCE_DATASET = "EV9V"

# 类别映射来源：EV9V raw/README.md 的 9-class 表（英文名保持原文，中文为直译）
VIEW_MAP = [
    ("PLHLA", "胸骨旁长轴切面", "Parasternal Long Axis View", "README 表原文"),
    ("PASA", "胸骨旁短轴切面", "Parasternal Short Axis View", "README 表原文（未注明水平，勿臆测）"),
    ("PMPALA", "肺动脉主干长轴切面", "Pulmonary Main Pulmonary Artery Long Axis View", "README 表原文"),
    ("PMVLSA", "二尖瓣水平胸骨旁短轴切面", "Parasternal Short Axis View at Mitral Valve Level", "README 表原文"),
    ("PPMLSA", "乳头肌水平胸骨旁短轴切面", "Parasternal Short Axis View at Papillary Muscle Level", "README 表原文"),
    ("PMASA", "心尖水平胸骨旁短轴切面", "Parasternal Short Axis View at Apical Level", "README 表原文"),
    ("A4C", "心尖四腔切面", "Apical 4-Chamber View", "README 表原文"),
    ("A5C", "心尖五腔切面", "Apical 5-Chamber View", "README 表原文"),
    ("SC4C", "剑突下四腔切面", "Subcostal 4-Chamber View", "README 表原文"),
]
LABEL_ZH = {c: zh for c, zh, _, _ in VIEW_MAP}
LABEL_EN = {c: en for c, _, en, _ in VIEW_MAP}

SPLIT_FILES = [
    ("train_labeled.txt", "train"),
    ("validation_labeled.txt", "val"),
    ("test_labeled.txt", "test"),
]


def main():
    _, profile = load_config()
    reg = load_registry()
    src_root = source_root(SOURCE_ID, profile, reg)
    raw_dir = os.path.join(src_root, "raw")
    tdir = task_dir(TASK_DIR)

    # ---------- 读取原始标签 ----------
    labels = {}          # video -> (split, code)
    per_split_order = []  # (split, video, code)
    for fn, split in SPLIT_FILES:
        p = os.path.join(raw_dir, fn)
        with open(p, encoding="utf-8") as f:
            for ln, line in enumerate(f, 1):
                parts = line.split()
                if not parts:
                    continue
                if len(parts) != 2:
                    raise ValueError(f"{fn}:{ln} expected 2 fields, got {line!r}")
                name, code = parts
                if code not in LABEL_ZH:
                    raise ValueError(f"unknown EV9V class {code!r} at {fn}:{ln}")
                if name in labels:
                    raise ValueError(f"duplicate video {name} in label files")
                labels[name] = (split, code)
                per_split_order.append((split, name, code))

    # ---------- 核验 Videos.tar mp4 成员 ----------
    tar_path = os.path.join(src_root, "Videos.tar")
    members = {}
    with tarfile.open(tar_path) as tf:
        for m in tf:
            if m.isfile() and m.name.lower().endswith(".mp4"):
                base = os.path.basename(m.name)[:-4]
                members[base] = m.name
    missing_media = sorted(set(labels) - set(members))
    extra_media = sorted(set(members) - set(labels))

    # ---------- 拆分一致性 ----------
    seen = collections.defaultdict(set)
    for s, n, _ in per_split_order:
        seen[n].add(s)
    cross_split = [n for n, s in seen.items() if len(s) > 1]

    # ---------- 输出：原始标签副本（字节级复制） ----------
    orig_dir = os.path.join(tdir, "annotations", "original_labels", SOURCE_DATASET)
    os.makedirs(orig_dir, exist_ok=True)
    for fn, _ in SPLIT_FILES:
        shutil.copyfile(os.path.join(raw_dir, fn), os.path.join(orig_dir, fn))

    # ---------- 输出：标准化标签映射 ----------
    norm_dir = os.path.join(tdir, "annotations", "normalized_labels")
    write_csv(
        os.path.join(norm_dir, "view_label_mapping.csv"),
        ["raw_code", "normalized_label", "label_name_zh", "label_name_en", "source_note"],
        [[c, c, zh, en, note] for c, zh, en, note in VIEW_MAP],
    )

    # ---------- 输出：官方 split 清单 ----------
    split_rows = [[n, c, s] for s, n, c in per_split_order]
    write_csv(
        os.path.join(tdir, "splits", "EV9V_official_split.csv"),
        ["video_name", "label", "split"],
        split_rows,
    )

    # ---------- 输出：样本 JSONL ----------
    samples = []
    for s, name, code in per_split_order:
        if name not in members:
            continue
        samples.append({
            "sample_id": f"T1_EV9V_{name}",
            "task_id": TASK_ID,
            "source_dataset": SOURCE_DATASET,
            "input": {"media_ref": f"{SOURCE_ID}:Videos.tar::{members[name]}"},
            "question": "请判断这段心脏超声视频对应的标准切面，并返回标准化类别代码。",
            "target": {"label": code, "label_name": LABEL_ZH[code]},
            "split": s,
        })
    write_jsonl(os.path.join(tdir, "indexes", "view_classification.jsonl"), samples)

    # ---------- 审计 ----------
    split_cnt = collections.Counter(x[0] for x in per_split_order)
    class_cnt = collections.Counter(x[2] for x in per_split_order)
    split_class = collections.defaultdict(collections.Counter)
    for s, n, c in per_split_order:
        split_class[s][c] += 1
    sids = [r["sample_id"] for r in samples]

    audit = {
        "task_id": TASK_ID,
        "stage": "Stage 1",
        "sources": [SOURCE_DATASET],
        "coverage": "EV9V single_cine (video-level) only; single_image / multi_image 未在本轮构建",
        "counts": {
            "raw_label_rows": len(per_split_order),
            "unique_videos": len(labels),
            "samples": len(samples),
            "by_split": dict(split_cnt),
            "by_class": dict(class_cnt),
            "split_class_counts": {s: dict(split_class[s]) for s in split_class},
        },
        "checks": {
            "duplicate_video_in_labels": len(per_split_order) - len(labels),
            "video_cross_split": len(cross_split),
            "videos_in_tar": len(members),
            "labels_without_media": len(missing_media),
            "media_without_label": len(extra_media),
            "duplicate_sample_id": len(sids) - len(set(sids)),
            "labels_without_media_examples": missing_media[:5],
            "media_without_label_examples": extra_media[:5],
        },
        "limits": [
            "EV9V 视频级 9 类标签按官方 split；README 声明按患者划分（504/72/127 patients），但本地标签不含患者键，无法独立复核患者级隔离。",
            "Only single_cine video-level built; frame-level single_image (Images.tar) / multi_image not built in this round.",
            "中文名称为 raw/README.md 英文名的直译，未做临床术语二次审定；PASA README 未注明短轴水平。",
        ],
    }
    write_json(os.path.join(tdir, "audits", "quality_audit.json"), audit)

    md = f"""# T1 质量审计 · VIEW_CLASSIFICATION (Stage 1)

- 来源：EV9V（`N02_EV9V`），只读 `raw/*_labeled.txt` 与 `Videos.tar` 成员名。
- 样本数：**{len(samples)}**（单 Cine 视频级）；split：{dict(split_cnt)}。
- 9 类计数：{dict(sorted(class_cnt.items()))}。
- 核验：标签 {len(per_split_order)} 行 / 唯一视频 {len(labels)}；跨 split 视频 **{len(cross_split)}**；`Videos.tar` 内 mp4 **{len(members)}** 个；缺媒体 **{len(missing_media)}**；无标签媒体 **{len(extra_media)}**；重复 sample_id **{len(sids)-len(set(sids))}**。
- 未构建项：EV9V 单图抽帧（`Images.tar`）与多图逐图形态未在本轮生成（保留到后续帧级构建）；本轮只交付视频级分类。
- 限制：
  1. 官方 split 依据 raw/README（README 称患者级 504/72/127 patients）；本地标签不含患者键，无法独立复核患者级隔离。
  2. 中文名称为 raw/README.md 英文名称的直译，其中 PASA 原文仅称 "Parasternal Short Axis View"（未注明水平）。
  3. 未使用任何分类器预测作为标签。
"""
    write_text(os.path.join(tdir, "audits", "quality_audit.md"), md)

    card = f"""# T1 · VIEW_CLASSIFICATION —— 数据卡（Stage 1 已构建部分）

- 任务：标准切面识别（规范 §3 T1）；本文件对应 **EV9V 单 Cine 视频级**子任务。
- 数据源：EV9V 九视图超声心动图视频数据集（`N02_EV9V`，CC BY 4.0）。
- 源文件：`raw/train_labeled.txt`、`raw/validation_labeled.txt`、`raw/test_labeled.txt`；媒体在 `Videos.tar` 内 `Videos/<video>.mp4`。
- 标签：9 类视频级专家切面标签；类别定义见 `annotations/normalized_labels/view_label_mapping.csv`（raw/README.md 原文）。
- 官方 split：train 3,683 / validation 567 / test 888；本任务使用 train / val / test 命名。
- 样本：`indexes/view_classification.jsonl`，{len(samples)} 行。
  - 字段（§6.1 最小字段）：`sample_id`、`task_id`、`source_dataset`、`input`、`question`、`target`、`split`。
  - `input`：`{{"media_ref": "N02_EV9V:Videos.tar::Videos/<video>.mp4"}}`（相对数据源根目录，无本机绝对路径）。
  - `target`：`{{"label": "<code>", "label_name": "<中文直译名>"}}`。
- 原始标签副本：`annotations/original_labels/EV9V/*.txt`（未修改）。
- 划分：`splits/EV9V_official_split.csv`。
- 审计：`audits/quality_audit.md` / `.json`。
- 本轮未做：EV9V 帧级单图 / 多图任务（`Images.tar` 910,579 帧未抽帧），待后续阶段；不使用任何预测模型标签。
"""
    write_text(os.path.join(tdir, "metadata", "dataset_card.md"), card)

    print(f"T1 done: samples={len(samples)} splits={dict(split_cnt)}; "
          f"missing_media={len(missing_media)} extra_media={len(extra_media)} cross_split={len(cross_split)}")


if __name__ == "__main__":
    main()
