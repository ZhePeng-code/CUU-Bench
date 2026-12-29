# -*- coding: utf-8 -*-
"""T6 LV_GEOMETRY_MEASUREMENT · Stage 1 构建（EchoNet-LVH 指定帧）。

设计：
- 以 (HashedFileName, phase, Frame) 为样本单元，聚合该帧的全部测量行；
- phase 由原始 Calc 后缀 d/s 映射为 ED/ES（数据集字段命名，保留原义）；
- 输出 value_mm（原值 ×10，单位换算列为 provisional 待核）+ 归一化线段端点 + frame_index；
- 排除数值字段非法行（并记录：其中 12 行 Frames 字段疑似 PHI，报告只记数量/列名，不复发原值）；
- 不复制未脱敏原始 CSV；original_labels 仅放脱敏副本。
"""
import collections
import csv
import io
import os
import zipfile

from stage1_common import (
    load_config, load_registry, source_root, task_dir, write_csv, write_json,
    write_jsonl, write_text,
)

TASK_ID = "LV_GEOMETRY_MEASUREMENT"
TASK_DIR = "T6_LV_GEOMETRY_MEASUREMENT"
SOURCE_ID = "K03_ECHONET_LVH"
SOURCE_DATASET = "EchoNet-LVH"

CALC_ORDER = ["IVSd", "LVIDd", "LVPWd", "IVSs", "LVIDs", "LVPWs"]
CALC_INFO = {
    "IVSd": ("室间隔舒张末期厚度", "ED"),
    "LVIDd": ("左室舒张末期内径", "ED"),
    "LVPWd": ("左室后壁舒张末期厚度", "ED"),
    "IVSs": ("室间隔收缩末期厚度", "ES"),
    "LVIDs": ("左室收缩末期内径", "ES"),
    "LVPWs": ("左室后壁收缩末期厚度", "ES"),
}
NUM_COLS = ["CalcValue", "Frame", "X1", "X2", "Y1", "Y2", "Frames", "FPS", "Width", "Height"]
SPLIT_ORDER = {"train": 0, "val": 1, "test": 2}


def is_num(s):
    try:
        float(s)
        return True
    except Exception:
        return False


def main():
    _, profile = load_config()
    reg = load_registry()
    src_root = source_root(SOURCE_ID, profile, reg)
    zip_path = os.path.join(src_root, "EchoNet-LVH.zip")
    tdir = task_dir(TASK_DIR)

    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        avi_members = {n.rsplit("/", 1)[-1][:-4]: n for n in names if n.lower().endswith(".avi")}
        with z.open("MeasurementsList.csv") as fh:
            text = fh.read().decode("utf-8", errors="replace")
    rows = list(csv.DictReader(io.StringIO(text)))
    header = next(csv.reader(io.StringIO(text.splitlines()[0])))

    # ---------- 校验/剔除 ----------
    invalid_rows = []
    invalid_by_col = collections.Counter()
    bad_values = {}
    valid_rows = []
    for i, r in enumerate(rows, 2):
        badcols = [c for c in NUM_COLS if not is_num(r[c])]
        if badcols:
            invalid_rows.append(r)
            for c in badcols:
                invalid_by_col[c] += 1
                if c == "Frames" and not is_num(r[c]):
                    bad_values[c] = bad_values.get(c, 0) + 1
        else:
            valid_rows.append(r)

    bad_videos = {r["HashedFileName"] for r in invalid_rows}
    valid_videos = {r["HashedFileName"] for r in valid_rows}
    excluded_videos = bad_videos - valid_videos

    # 检查：所有样本视频均在 zip 中
    valid_videos_in_zip = valid_videos & set(avi_members)

    # 检查：每视频 split 一致
    v_splits = collections.defaultdict(set)
    for r in valid_rows:
        v_splits[r["HashedFileName"]].add(r["split"])
    multi_split_videos = [v for v, s in v_splits.items() if len(s) > 1]

    # 检查：同一 (视频, Calc, Frame) 不重复；同一帧不会同时含 ED/ES
    key_dup = collections.Counter((r["HashedFileName"], r["Calc"], r["Frame"]) for r in valid_rows)
    dup_calc_frame = sum(1 for v in key_dup.values() if v > 1)

    # ---------- 按 (video, phase, frame) 分组 ----------
    groups = collections.defaultdict(list)
    for r in valid_rows:
        phase = CALC_INFO[r["Calc"]][1]
        groups[(r["HashedFileName"], phase, int(float(r["Frame"])))].append(r)

    video_phase = collections.defaultdict(set)
    for v, ph, fr in groups:
        video_phase[v].add(ph)
    frame_both_phase = 0
    # 同一视频同一帧是否同时有 ED 与 ES（检查用）
    vid_frame_phases = collections.defaultdict(set)
    for v, ph, fr in groups:
        vid_frame_phases[(v, fr)].add(ph)
    frame_both_phase = sum(1 for s in vid_frame_phases.values() if len(s) > 1)

    # ---------- 构建样本 ----------
    samples = []
    for (v, phase, frame), grp in groups.items():
        rs = sorted(grp, key=lambda x: CALC_ORDER.index(x["Calc"]))
        W = float(rs[0]["Width"]); H = float(rs[0]["Height"])
        split = rs[0]["split"]
        measurements = []
        items_txt = []
        for r in rs:
            raw = float(r["CalcValue"])
            value_mm = round(raw * 10.0, 4)  # cm -> mm provisional（见 metadata）
            kp = [
                [round(float(r["X1"]) / W, 6), round(float(r["Y1"]) / H, 6)],
                [round(float(r["X2"]) / W, 6), round(float(r["Y2"]) / H, 6)],
            ]
            measurements.append({
                "calc": r["Calc"],
                "name": CALC_INFO[r["Calc"]][0],
                "value_mm": value_mm,
                "keypoints": kp,
            })
            items_txt.append(f"{CALC_INFO[r['Calc']][0]}（{r['Calc']}）")
        samples.append({
            "sample_id": f"T6_ECHONET_LVH_{v}_{phase}_f{frame}",
            "task_id": TASK_ID,
            "source_dataset": SOURCE_DATASET,
            "input": {
                "media_ref": f"{SOURCE_ID}:EchoNet-LVH.zip::{avi_members[v]}",
                "frame_index": frame,
            },
            "question": f"请在该胸骨旁长轴视频的第 {frame} 帧，测量并返回以下指标及其测量线段端点：{'、'.join(items_txt)}。",
            "target": {"frame_index": frame, "phase": phase, "measurements": measurements},
            "split": split,
        })
    samples.sort(key=lambda s: (SPLIT_ORDER.get(s["split"], 9),
                                s["target"]["phase"] != "ED",
                                s["sample_id"]))

    write_jsonl(os.path.join(tdir, "indexes", "lv_geometry_measurement.jsonl"), samples)

    # ---------- 原始标签：脱敏副本（不放未脱敏 raw） ----------
    orig_dir = os.path.join(tdir, "annotations", "original_labels", SOURCE_DATASET)
    os.makedirs(orig_dir, exist_ok=True)
    san_path = os.path.join(orig_dir, "MeasurementsList_sanitized.csv")
    with open(san_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        for r in rows:
            out = []
            for c in header:
                val = r.get(c, "")
                if c == "Frames" and not is_num(val):
                    val = "[REDACTED_SUSPECTED_PHI]"
                out.append(val)
            w.writerow(out)

    write_text(os.path.join(orig_dir, "PROVENANCE.md"), f"""# 原始标签来源与脱敏说明（EchoNet-LVH MeasurementsList.csv）

- 原始来源：`{SOURCE_ID}:EchoNet-LVH.zip::MeasurementsList.csv`（46,699 行 + 表头）
- **未复制未脱敏原表**：原始表中 {invalid_by_col.get('Frames', 0)} 行的 `Frames` 字段为非数值字符串（形态疑似个人姓名/PHI，涉 {bad_values.get('Frames', 0)} 行）。
- 本目录 `MeasurementsList_sanitized.csv`：逐行保留所有字段原值，仅将上述非数值 `Frames` 单元替换为 `[REDACTED_SUSPECTED_PHI]`；另 {invalid_by_col.get('FPS', 0)} 行 `FPS` 为空字符串，保持原样。
- 样本索引已**整段排除**含非法数值字段的行（{len(invalid_rows)} 行 / {len(bad_videos)} 视频；所有非法行所属视频均无有效行）。
- 建议：向数据发布方报告该字段异常并确认 PHI 风险；不要在公开报告/日志中复现原值。
""")

    # ---------- 标准化标签映射 ----------
    write_csv(
        os.path.join(tdir, "annotations", "normalized_labels", "measurement_mapping.csv"),
        ["calc", "name_zh", "phase", "unit_source_assumed", "to_mm_rule", "keypoints_rule", "note"],
        [
            [c, CALC_INFO[c][0], CALC_INFO[c][1], "cm（provisional，待核）",
             "value_mm = CalcValue × 10; round 4",
             "x=X/Width, y=Y/Height（原像素坐标→[0,1]）；两行端点 [X1,Y1],[X2,Y2]",
             "Calc 名称与 d/s 后缀源于原始列；相位映射 d→ED、s→ES；原始未给单位列"]
            for c in CALC_ORDER
        ],
    )

    # ---------- split 清单 ----------
    all_videos = {r["HashedFileName"] for r in rows}
    split_by_video = {}
    for r in rows:
        split_by_video.setdefault(r["HashedFileName"], r["split"])
    split_rows = []
    for v in sorted(all_videos):
        split_rows.append([v, split_by_video[v], "true" if v in valid_videos else "false",
                           "" if v in valid_videos else "rows_have_invalid_numeric_fields"])
    write_csv(
        os.path.join(tdir, "splits", "EchoNet-LVH_official_split.csv"),
        ["HashedFileName", "split", "used_in_stage1", "exclusion_reason"],
        split_rows,
    )

    # ---------- 审计 ----------
    per_split = collections.Counter(s["split"] for s in samples)
    per_phase = collections.Counter(s["target"]["phase"] for s in samples)
    per_size = collections.Counter(len(s["target"]["measurements"]) for s in samples)
    calc_counts = collections.Counter()
    vals = collections.defaultdict(list)
    kp_minx, kp_maxx, kp_miny, kp_maxy = 1e9, -1e9, 1e9, -1e9
    for s in samples:
        for m in s["target"]["measurements"]:
            calc_counts[m["calc"]] += 1
            vals[m["calc"]].append(m["value_mm"])
            for p in m["keypoints"]:
                kp_minx = min(kp_minx, p[0]); kp_maxx = max(kp_maxx, p[0])
                kp_miny = min(kp_miny, p[1]); kp_maxy = max(kp_maxy, p[1])

    audit = {
        "task_id": TASK_ID,
        "stage": "Stage 1",
        "sources": [SOURCE_DATASET],
        "counts": {
            "raw_rows": len(rows),
            "valid_rows": len(valid_rows),
            "invalid_rows": len(invalid_rows),
            "invalid_by_column": dict(invalid_by_col),
            "videos_total": len(all_videos),
            "videos_valid": len(valid_videos),
            "videos_excluded": len(excluded_videos),
            "samples": len(samples),
            "by_split": dict(per_split),
            "by_phase": dict(per_phase),
            "group_size_dist": dict(sorted(per_size.items())),
            "calc_counts": dict(calc_counts),
        },
        "checks": {
            "valid_videos_in_zip": len(valid_videos_in_zip),
            "valid_videos_not_in_zip": len(valid_videos - set(avi_members)),
            "video_multi_split": len(multi_split_videos),
            "duplicate_video_calc_frame": dup_calc_frame,
            "same_video_frame_both_phase": frame_both_phase,
            "keypoint_x_min": kp_minx, "keypoint_x_max": kp_maxx,
            "keypoint_y_min": kp_miny, "keypoint_y_max": kp_maxy,
        },
        "value_mm_ranges": {
            c: {"min": min(v), "max": max(v), "median": sorted(v)[len(v) // 2]}
            for c, v in vals.items()
        },
        "limits": [
            "CalcValue 单位未在本地数据说明标注；按 cm → mm（×10）换算，属 provisional，待数据提供方/医生确认；保留脱敏原始值副本以便复核。",
            "12 行 Frames 字段为疑似 PHI 非数值字符串（3 视频，所有行被排除）；另有 37 行 FPS 为空（10 视频）；合计 49 行 / 13 视频被排除，未进入样本。",
            "同一 (视频, Calc) 存在 282 组跨帧重复测量（不同 Frame/数值），本构建按 (视频, 相位, 帧) 分组保留为独立样本，不用平均替代。",
            "HashedFileName 无患者键：官方 split 为视频级；无法本地复核患者级隔离。",
        ],
    }
    write_json(os.path.join(tdir, "audits", "quality_audit.json"), audit)

    write_text(os.path.join(tdir, "audits", "quality_audit.md"), f"""# T6 质量审计 · LV_GEOMETRY_MEASUREMENT (Stage 1)

- 来源：EchoNet-LVH `MeasurementsList.csv`（zip 内只读）。
- 行：{len(rows)} 原始 → **{len(valid_rows)} 有效** / {len(invalid_rows)} 非法；涉及视频 {len(all_videos)} → 有效 {len(valid_videos)} / 排除 **{len(excluded_videos)}**。
- 非法字段分布：`{dict(invalid_by_col)}`（其中 `Frames` 非数值 {invalid_by_col.get('Frames',0)} 行疑似 PHI，已脱敏不复发；`FPS` 为空 {invalid_by_col.get('FPS',0)} 行）。
- 样本：**{len(samples)}**（按视频 × 相位 × 帧聚合，每组 1–3 个测量）；split {dict(per_split)}；phase {dict(per_phase)}；组大小分布 {dict(sorted(per_size.items()))}。
- 每类测量出现次数（组内项）：{dict(calc_counts)}。
- 校验：有效视频在 zip 中 {len(valid_videos_in_zip)}/{len(valid_videos)}；视频跨 split {len(multi_split_videos)}；同 (视频,Calc,帧) 重复 {dup_calc_frame}；同帧同时含 ED/ES {frame_both_phase}；归一化端点范围 x[{kp_minx:.3f},{kp_maxx:.3f}] y[{kp_miny:.3f},{kp_maxy:.3f}]。
- 待核：CalcValue 单位（本构建按 cm→mm ×10，provisional）；相位由 Calc 后缀 d/s 映射；无患者键无法独立复核患者级 split。
- PII 处理：原始 CSV 未复制进任务目录；仅生成脱敏副本（非数值 Frames → `[REDACTED_SUSPECTED_PHI]`）。建议向数据发布方报告。
""")

    write_text(os.path.join(tdir, "metadata", "dataset_card.md"), f"""# T6 · LV_GEOMETRY_MEASUREMENT —— 数据卡（Stage 1）

- 任务：左室几何结构定量测量（规范 §3 T6），输入 PLAX 单 Cine 的指定帧，输出测量值 + 线段端点 + 帧索引。
- 数据源：EchoNet-LVH（`K03_ECHONET_LVH`，Stanford Research Use Agreement）。
- 媒体引用：`K03_ECHONET_LVH:EchoNet-LVH.zip::Batch{{N}}/<HashedFileName>.avi`（原视频不复制）。
- 原始测量：`MeasurementsList.csv`（注册超声技师测量 + 三级超声医师审核）：
  `Calc ∈ {{IVSd,LVPWd,LVIDd,LVIDs,LVPWs,IVSs}}`；`CalcValue`；`Frame`；`X1,X2,Y1,Y2`（卡尺线两端点）；`Width,Height`。
- 样本：`indexes/lv_geometry_measurement.jsonl`，**{len(samples)}** 行，按 `(HashedFileName, phase, Frame)` 聚合；每组 1–3 个测量项。
  - `sample_id`: `T6_ECHONET_LVH_<video>_<ED|ES>_f<frame>`
  - `input`: `{{"media_ref": "...zip::BatchN/<video>.avi", "frame_index": <int>}}`
  - `question`: 请在该胸骨旁长轴视频的第 <frame> 帧，测量并返回以下指标及其测量线段端点：<指标列表>。
  - `target`:
    ```json
    {{"frame_index": 94, "phase": "ED", "measurements": [
      {{"calc": "IVSd", "name": "室间隔舒张末期厚度", "value_mm": 8.381, "keypoints": [[x1,y1],[x2,y2]]}}
    ]}}
    ```
  - `split`: 原始 `split` 列（train/val/test）。
- 数值归一化：
  - `value_mm = CalcValue × 10`（**单位未在本地数据说明标注，按 cm→mm 换算，provisional 待核**）。
  - `keypoints`: `x = X / Width`, `y = Y / Height`（归一化到 [0,1]，6 位小数），顺序为原始 `(X1,Y1) → (X2,Y2)`（未交换）。
  - `phase`: 原始 Calc 后缀 `d` → `ED`（舒张末期），`s` → `ES`（收缩末期）。
- 数据排除/脱敏：
  - 49 行非法数值行 / 13 视频被排除（其中 12 行 `Frames` 非数值，疑似 PHI 姓名串；37 行 `FPS` 为空）。
  - `annotations/original_labels/EchoNet-LVH/MeasurementsList_sanitized.csv` 为脱敏副本；原表未复制到任务目录。
- 审计：`audits/quality_audit.md`。
- 未解决：单位确认、患者键/患者级 split 复核；未将单壁厚阈值转为 LVH 诊断。
""")

    print(f"T6 done: samples={len(samples)} valid_rows={len(valid_rows)} invalid_rows={len(invalid_rows)} "
          f"excluded_videos={len(excluded_videos)} splits={dict(per_split)}")


if __name__ == "__main__":
    main()
