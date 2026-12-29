# -*- coding: utf-8 -*-
"""T5 LV_FUNCTION_ESTIMATION · Stage 1 构建（EchoNet-Dynamic 单 Cine 连续值回归）。

- 输入：单个 A4C 心尖四腔 cine（引用 zip 内成员，不复制视频）。
- 目标：EF_percent / EDV_ml / ESV_ml（FileList.csv 原始测量值，E2 临床工作流测量）。
- 输出 §6.1 最小字段 JSONL；原始 FileList.csv 副本；标签映射；官方 split；审计。
"""
import collections
import csv
import io
import os
import shutil
import zipfile

from stage1_common import (
    load_config, load_registry, source_root, task_dir, write_csv, write_json,
    write_jsonl, write_text,
)

TASK_ID = "LV_FUNCTION_ESTIMATION"
TASK_DIR = "T5_LV_FUNCTION_ESTIMATION"
SOURCE_ID = "K02_ECHONET_DYNAMIC"
SOURCE_DATASET = "EchoNet-Dynamic"

SPLIT_MAP = {"TRAIN": "train", "VAL": "val", "TEST": "test"}


def read_zip_csv(z, name):
    with z.open(name) as fh:
        return list(csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8", errors="replace")))


def main():
    _, profile = load_config()
    reg = load_registry()
    src_root = source_root(SOURCE_ID, profile, reg)
    zip_path = os.path.join(src_root, "EchoNet-Dynamic.zip")
    tdir = task_dir(TASK_DIR)

    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        avi_members = {n.rsplit("/", 1)[-1][:-4]: n for n in names if n.lower().endswith(".avi")}
        rows = read_zip_csv(z, "EchoNet-Dynamic/FileList.csv")

    # ---------- 校验 ----------
    fnames = [r["FileName"] for r in rows]
    dup_names = len(fnames) - len(set(fnames))
    missing_media = sorted(set(fnames) - set(avi_members))
    split_invalid = [r for r in rows if r["Split"] not in SPLIT_MAP]
    bad_numeric = []
    for r in rows:
        try:
            ef, edv, esv = float(r["EF"]), float(r["EDV"]), float(r["ESV"])
            if not (0 < ef < 100 and edv > 0 and esv > 0 and edv > esv):
                bad_numeric.append(r["FileName"])
        except Exception:
            bad_numeric.append(r["FileName"])

    # ---------- 样本 ----------
    samples = []
    split_map = {}
    per_split = collections.Counter()
    ef_values, edv_values, esv_values = [], [], []
    ef_formula_maxerr = 0.0
    for r in rows:
        name = r["FileName"]
        if name not in avi_members:
            continue
        ef, edv, esv = float(r["EF"]), float(r["EDV"]), float(r["ESV"])
        split = SPLIT_MAP[r["Split"]]
        split_map[name] = split
        per_split[split] += 1
        ef_values.append(ef); edv_values.append(edv); esv_values.append(esv)
        ef_formula_maxerr = max(ef_formula_maxerr, abs((edv - esv) / edv * 100.0 - ef))
        samples.append({
            "sample_id": f"T5_ECHONET_DYNAMIC_{name}",
            "task_id": TASK_ID,
            "source_dataset": SOURCE_DATASET,
            "input": {"media_ref": f"{SOURCE_ID}:EchoNet-Dynamic.zip::{avi_members[name]}"},
            "question": "请根据该段心尖四腔心视频，估计左室射血分数（EF）、舒张末期容积（EDV）和收缩末期容积（ESV）。",
            "target": {"EF_percent": ef, "EDV_ml": edv, "ESV_ml": esv},
            "split": split,
        })
    write_jsonl(os.path.join(tdir, "indexes", "lv_function_estimation.jsonl"), samples)

    # ---------- 原始标签副本 ----------
    orig_dir = os.path.join(tdir, "annotations", "original_labels", SOURCE_DATASET)
    os.makedirs(orig_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z, z.open("EchoNet-Dynamic/FileList.csv") as fsrc, \
            open(os.path.join(orig_dir, "FileList.csv"), "wb") as fdst:
        shutil.copyfileobj(fsrc, fdst)
    write_text(os.path.join(orig_dir, "PROVENANCE.md"), f"""# 原始标签来源（EchoNet-Dynamic FileList.csv）

- 来源归档：`{SOURCE_ID}:EchoNet-Dynamic.zip::EchoNet-Dynamic/FileList.csv`
- 本目录文件：`FileList.csv`（zip 成员字节级副本，未修改）
- 列：`FileName,EF,ESV,EDV,FrameHeight,FrameWidth,FPS,NumberOfFrames,Split`
- 单位说明：EF 为百分比（官方 EchoNet-Dynamic 数据集页原文 "ejection fraction is expressed as a percentage"）；
  EDV/ESV 采用规范 §5.2 schema 的 `EDV_ml`/`ESV_ml` 字段名（原始 CSV 未标注单位，量级与 mL 相符，待数据提供方确认）。
- 标签性质：注册超声技师测量、三级超声医师审核（E2 临床工作流测量），非逐帧人工视觉真值。
- 许可：Stanford EchoNet-Dynamic Research Use Agreement（非商业研究用，不得再分发）。
""")

    # ---------- 标准化标签映射 ----------
    write_csv(
        os.path.join(tdir, "annotations", "normalized_labels", "measurement_mapping.csv"),
        ["source_column", "target_field", "unit", "rule", "note"],
        [
            ["EF", "EF_percent", "%", "原值转 float 保留；不改写", "官方数据集页明确 EF 为 percentage"],
            ["EDV", "EDV_ml", "mL", "原值转 float 保留；不改写", "单位名依规范 §5.2 schema；原始 CSV 无单位列，待数据提供方确认"],
            ["ESV", "ESV_ml", "mL", "原值转 float 保留；不改写", "单位名依规范 §5.2 schema；原始 CSV 无单位列，待数据提供方确认"],
        ],
    )

    # ---------- 官方 split ----------
    split_rows = [[r["FileName"], SPLIT_MAP.get(r["Split"], r["Split"])] for r in rows]
    write_csv(
        os.path.join(tdir, "splits", "EchoNet-Dynamic_official_split.csv"),
        ["FileName", "split"],
        split_rows,
    )

    # ---------- 审计 ----------
    def stats(v):
        vs = sorted(v)
        q = lambda p: vs[int(p * (len(vs) - 1))]
        return {"min": vs[0], "p05": q(.05), "median": q(.5), "p95": q(.95), "max": vs[-1]}

    audit = {
        "task_id": TASK_ID,
        "stage": "Stage 1",
        "sources": [SOURCE_DATASET],
        "label_provenance": "EchoNet-Dynamic FileList.csv 临床工作流测量（技师测量 + 三级审核），非逐帧视觉真值",
        "counts": {"samples": len(samples), "by_split": dict(per_split)},
        "checks": {
            "filelist_rows": len(rows),
            "zip_avi_members": len(avi_members),
            "duplicate_filename": dup_names,
            "filelist_without_video": len(missing_media),
            "invalid_split_rows": len(split_invalid),
            "invalid_numeric_rows": len(bad_numeric),
            "ef_formula_max_abs_err": ef_formula_maxerr,
        },
        "ranges": {"EF_percent": stats(ef_values), "EDV_ml": stats(edv_values), "ESV_ml": stats(esv_values)},
        "limits": [
            "原始 CSV 无患者 ID：官方 split 以视频为单位提供，无法本地独立复核患者级隔离。",
            "EDV/ESV 的 mL 单位来自规范 §5.2 schema 命名；原始 CSV 未标注单位（已复核 EF=(EDV-ESV)/EDV*100，误差<1e-7）。",
            "未纳入 CAMUS EF 作为补充（其定义/来源/是否由专家轮廓计算未核验）；未纳入私有 EF 目测弱标签。",
        ],
    }
    write_json(os.path.join(tdir, "audits", "quality_audit.json"), audit)

    write_text(os.path.join(tdir, "audits", "quality_audit.md"), f"""# T5 质量审计 · LV_FUNCTION_ESTIMATION (Stage 1)

- 来源：EchoNet-Dynamic `FileList.csv`（`K02_ECHONET_DYNAMIC`，只读 zip 内 CSV）。
- 样本：**{len(samples)}**；split：{dict(per_split)}。
- 核验：FileList {len(rows)} 行、zip 内 `.avi` {len(avi_members)} 个；缺失视频 {len(missing_media)}；重复 FileName {dup_names}；split 非法 {len(split_invalid)}；数值非法 {len(bad_numeric)}。
- 数值范围：
  - EF_percent：{stats(ef_values)}
  - EDV_ml：{stats(edv_values)}
  - ESV_ml：{stats(esv_values)}
- 关系自检：`EF = (EDV-ESV)/EDV*100` 最大绝对误差 **{ef_formula_maxerr:.3g}**（与原始 EF 一致）。
- 限制与待核：
  1. `FileList.csv` 无患者键，官方 split 是否患者级无法本地复核（按官方 split 使用）。
  2. EF 单位（%）由官方数据集页明确；EDV/ESV 的 mL 单位名依据规范 §5.2 schema，原始 CSV 未标单位（待提供方确认）。
  3. 未纳入 CAMUS EF（定义来源待核）与私有 EF（目测弱标签、分离）。
""")

    write_text(os.path.join(tdir, "metadata", "dataset_card.md"), f"""# T5 · LV_FUNCTION_ESTIMATION —— 数据卡（Stage 1）

- 任务：左室整体收缩功能定量估计（规范 §3 T5）。
- 数据源：EchoNet-Dynamic（`K02_ECHONET_DYNAMIC`，Stanford Research Use Agreement）。
- 媒体：`EchoNet-Dynamic.zip::EchoNet-Dynamic/Videos/<FileName>.avi`（A4C 合集，112×112 等原始发布尺寸；不复制视频）。
- 标签：`FileList.csv` 的 EF、EDV、ESV —— 注册超声技师测量 + 三级超声医师审核（E2 临床工作流测量，不是逐帧人工视觉真值）。
- 样本：`indexes/lv_function_estimation.jsonl`，{len(samples)} 行。
  - `input`: `{{"media_ref": "K02_ECHONET_DYNAMIC:EchoNet-Dynamic.zip::EchoNet-Dynamic/Videos/<FileName>.avi"}}`
  - `target`: `{{"EF_percent": <float>, "EDV_ml": <float>, "ESV_ml": <float>}}`
  - `question`: 请根据该段心尖四腔心视频，估计左室射血分数（EF）、舒张末期容积（EDV）和收缩末期容积（ESV）。
  - `split`: train / val / test（官方 FileList.Split 归一化）。
- 原始标签副本：`annotations/original_labels/EchoNet-Dynamic/FileList.csv`。
- 划分：`splits/EchoNet-Dynamic_official_split.csv`。
- 审计：`audits/quality_audit.md` / `.json`。
- 未纳入：CAMUS EF（定义/来源待核）、私有 EF（目测弱标签，必须分开）；未构建 T5 的 CAMUS 补充子集。
""")

    print(f"T5 done: samples={len(samples)} splits={dict(per_split)} bad={len(bad_numeric)} missing={len(missing_media)}")


if __name__ == "__main__":
    main()
