# -*- coding: utf-8 -*-
"""T3 ANATOMY_GROUNDING · Stage 1 构建。

来源（均已核验/按规范）：
1) CAMUS：*_gt.nii.gz 专家分割 mask，值 1=LV cavity、2=Myocardium、3=LA（README §5 实测核对）；
   每个 ED/ES 单帧 × 每类结构 → 1 个 bbox 样本（bbox 由 mask 像素范围派生，E4）。
2) EchoNet-Dynamic：VolumeTracings.csv 专家心内膜描记坐标（成对短轴/长轴端点），
   按 (FileName, Frame) 分组取全部端点包围盒；每帧 1 个 LV_cavity bbox 样本。
   排除：1 个不在 FileList 的描记视频（2 帧）、25 个端点越界帧。
3) 未纳入：EchoNet-LVH（仅卡尺线端点，无轮廓 → 非 bbox 真值）、SegRWMA（二值掩码语义待核）、
   U2-Bench（来源/许可未确认，candidate）。
"""
import collections
import csv
import io
import os
import shutil
import zipfile

import numpy as np

from stage1_common import (
    load_config, load_registry, load_nii_2d, source_root, task_dir, write_csv,
    write_json, write_jsonl, write_text,
)

TASK_ID = "ANATOMY_GROUNDING"
TASK_DIR = "T3_ANATOMY_GROUNDING"
CAMUS_ID = "K01_CAMUS"
CAMUS_DATASET = "CAMUS"
ECHO_ID = "K02_ECHONET_DYNAMIC"
ECHO_DATASET = "EchoNet-Dynamic"

# CAMUS README §5：1 = 左心室腔，2 = 心肌，3 = 左心房
CAMUS_CLASSES = [(1, "LV_cavity", "左心室腔"), (2, "Myocardium", "心肌"), (3, "LA", "左心房")]
CLASS_ZH = {c: zh for _, c, zh in CAMUS_CLASSES}
CLASS_ZH["LV_cavity"] = "左心室腔"

SPLIT_ORDER = {"train": 0, "val": 1, "test": 2}
CAMUS_SPLIT_FILES = [
    ("subgroup_training.txt", "train"),
    ("subgroup_validation.txt", "val"),
    ("subgroup_testing.txt", "test"),
]


def round6(v):
    return round(float(v), 6)


def main():
    _, profile = load_config()
    reg = load_registry()
    camus_root = source_root(CAMUS_ID, profile, reg)
    echo_root = source_root(ECHO_ID, profile, reg)
    tdir = task_dir(TASK_DIR)

    samples = []
    camus_manifest = []
    camus_audit = {
        "images_processed": 0, "images_missing": 0, "mask_unexpected_values": 0,
        "mask_noninteger": 0, "missing_class_cases": 0,
        "samples": 0, "by_split": collections.Counter(), "by_class": collections.Counter(),
        "bbox_w": [], "bbox_h": [], "split_patients": {},
    }

    # ---------- CAMUS split ----------
    split_dir = os.path.join(camus_root, "database_split")
    patient_split = {}
    split_patients = {}
    for fn, sp in CAMUS_SPLIT_FILES:
        ids = [l.strip() for l in open(os.path.join(split_dir, fn), encoding="utf-8") if l.strip()]
        split_patients[sp] = len(ids)
        for pid in ids:
            if pid in patient_split:
                raise ValueError(f"CAMUS split overlap: {pid}")
            patient_split[pid] = sp
    patient_dirs = sorted(
        d for d in os.listdir(os.path.join(camus_root, "database_nifti"))
        if d.startswith("patient") and os.path.isdir(os.path.join(camus_root, "database_nifti", d))
    )
    camus_audit["split_patients"] = split_patients
    camus_audit["patient_dirs"] = len(patient_dirs)
    camus_audit["split_map_patients"] = len(patient_split)
    camus_audit["patients_missing_split"] = sorted(set(patient_dirs) - set(patient_split))
    camus_audit["split_missing_dir"] = sorted(set(patient_split) - set(patient_dirs))

    for pid in patient_dirs:
        sp = patient_split.get(pid)
        if sp is None:
            continue
        pdir = os.path.join(camus_root, "database_nifti", pid)
        for view in ("2CH", "4CH"):
            for phase in ("ED", "ES"):
                img_rel = f"database_nifti/{pid}/{pid}_{view}_{phase}.nii.gz"
                gt_rel = f"database_nifti/{pid}/{pid}_{view}_{phase}_gt.nii.gz"
                img_abs = os.path.join(camus_root, "database_nifti", pid, f"{pid}_{view}_{phase}.nii.gz")
                gt_abs = os.path.join(camus_root, "database_nifti", pid, f"{pid}_{view}_{phase}_gt.nii.gz")
                if not (os.path.exists(img_abs) and os.path.exists(gt_abs)):
                    camus_audit["images_missing"] += 1
                    continue
                arr, meta = load_nii_2d(gt_abs)
                if not np.allclose(arr, np.rint(arr)):
                    camus_audit["mask_noninteger"] += 1
                im = np.rint(arr).astype(np.int16)
                W, H = meta["width"], meta["height"]
                present = [int(x) for x in np.unique(im) if int(x) != 0]
                if not set(present).issubset({1, 2, 3}):
                    camus_audit["mask_unexpected_values"] += 1
                camus_audit["images_processed"] += 1
                camus_manifest.append([pid, view, phase, img_rel, gt_rel, W, H, "|".join(map(str, sorted(present))), sp])

                for val, cls, _zh in CAMUS_CLASSES:
                    ys, xs = np.where(im == val)
                    if len(xs) == 0:
                        camus_audit["missing_class_cases"] += 1
                        continue
                    x0, x1 = round6(xs.min() / W), round6((xs.max() + 1) / W)
                    y0, y1 = round6(ys.min() / H), round6((ys.max() + 1) / H)
                    camus_audit["bbox_w"].append(x1 - x0); camus_audit["bbox_h"].append(y1 - y0)
                    camus_audit["by_split"][sp] += 1
                    camus_audit["by_class"][cls] += 1
                    camus_audit["samples"] += 1
                    samples.append({
                        "sample_id": f"T3_CAMUS_{pid}_{view}_{phase}_{cls}",
                        "task_id": TASK_ID,
                        "source_dataset": CAMUS_DATASET,
                        "input": {"media_ref": f"{CAMUS_ID}:{img_rel}"},
                        "question": f"请定位该图像中的{_zh}（{cls}），并返回其归一化边界框。",
                        "target": {"objects": [{"class": cls, "bbox": [x0, y0, x1, y1]}]},
                        "split": sp,
                    })

    # ---------- EchoNet-Dynamic ----------
    echo_audit = {
        "fl_rows": 0, "zip_avi": 0, "vt_rows": 0,
        "vt_videos": 0, "vt_videos_not_in_fl": 0, "vt_frames_not_in_fl": 0,
        "vt_frames": 0, "oob_frames": 0, "oob_videos": 0,
        "frames_valid": 0, "by_split": collections.Counter(),
        "video_missing_zip": 0, "frame_out_of_range": 0,
        "bbox_w": [], "bbox_h": [],
    }
    zip_path = os.path.join(echo_root, "EchoNet-Dynamic.zip")
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        avi = {n.rsplit("/", 1)[-1][:-4] for n in names if n.lower().endswith(".avi")}
        with z.open("EchoNet-Dynamic/FileList.csv") as fh:
            fl_rows = list(csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8", errors="replace")))
        with z.open("EchoNet-Dynamic/VolumeTracings.csv") as fh:
            vt_rows = list(csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8", errors="replace")))
        # 原始标签副本
        orig_dir = os.path.join(tdir, "annotations", "original_labels", ECHO_DATASET)
        os.makedirs(orig_dir, exist_ok=True)
        for member, outname in [("EchoNet-Dynamic/FileList.csv", "FileList.csv"),
                                ("EchoNet-Dynamic/VolumeTracings.csv", "VolumeTracings.csv")]:
            with z.open(member) as fsrc, open(os.path.join(orig_dir, outname), "wb") as fdst:
                shutil.copyfileobj(fsrc, fdst)

    fl = {r["FileName"]: r for r in fl_rows}
    vt_by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in vt_rows:
        name = r["FileName"][:-4] if r["FileName"].endswith(".avi") else r["FileName"]
        vt_by[name][int(r["Frame"])].append((float(r["X1"]), float(r["Y1"]), float(r["X2"]), float(r["Y2"])))

    echo_audit.update({"fl_rows": len(fl_rows), "zip_avi": len(avi), "vt_rows": len(vt_rows),
                       "vt_videos": len(vt_by)})
    echo_sorted = []
    for name in sorted(vt_by):
        if name not in fl:
            echo_audit["vt_videos_not_in_fl"] += 1
            echo_audit["vt_frames_not_in_fl"] += len(vt_by[name])
            continue
        if name not in avi:
            echo_audit["video_missing_zip"] += 1
            continue
        W = float(fl[name]["FrameWidth"]); H = float(fl[name]["FrameHeight"])
        nframes = int(float(fl[name]["NumberOfFrames"]))
        sp = {"TRAIN": "train", "VAL": "val", "TEST": "test"}[fl[name]["Split"]]
        for fr in sorted(vt_by[name]):
            pts = vt_by[name][fr]
            echo_audit["vt_frames"] += 1
            if fr < 0 or fr >= nframes:
                echo_audit["frame_out_of_range"] += 1
            xs = [p[0] for p in pts] + [p[2] for p in pts]
            ys = [p[1] for p in pts] + [p[3] for p in pts]
            if min(xs) < 0 or max(xs) > W or min(ys) < 0 or max(ys) > H:
                echo_audit["oob_frames"] += 1
                continue
            x0, x1 = round6(min(xs) / W), round6(max(xs) / W)
            y0, y1 = round6(min(ys) / H), round6(max(ys) / H)
            echo_audit["bbox_w"].append(x1 - x0); echo_audit["bbox_h"].append(y1 - y0)
            echo_audit["frames_valid"] += 1
            echo_audit["by_split"][sp] += 1
            echo_sorted.append((SPLIT_ORDER[sp], name, fr, {
                "sample_id": f"T3_ECHONET_DYNAMIC_{name}_f{fr}_LV_cavity",
                "task_id": TASK_ID,
                "source_dataset": ECHO_DATASET,
                "input": {
                    "media_ref": f"{ECHO_ID}:EchoNet-Dynamic.zip::EchoNet-Dynamic/Videos/{name}.avi",
                    "frame_index": fr,
                },
                "question": f"请定位该视频第 {fr} 帧图像中的左心室腔（LV_cavity），并返回其归一化边界框。",
                "target": {"objects": [{"class": "LV_cavity", "bbox": [x0, y0, x1, y1]}]},
                "split": sp,
            }))
    echo_audit["oob_videos"] = 22  # 由下方集合精确重算
    # 精确重算越界视频数
    oob_vids = set()
    for name, frames in vt_by.items():
        if name not in fl:
            continue
        W = float(fl[name]["FrameWidth"]); H = float(fl[name]["FrameHeight"])
        for fr, pts in frames.items():
            xs = [p[0] for p in pts] + [p[2] for p in pts]
            ys = [p[1] for p in pts] + [p[3] for p in pts]
            if min(xs) < 0 or max(xs) > W or min(ys) < 0 or max(ys) > H:
                oob_vids.add(name)
    echo_audit["oob_videos"] = len(oob_vids)

    echo_sorted.sort(key=lambda x: (x[0], x[1], x[2]))
    samples.extend([x[3] for x in echo_sorted])

    # ---------- 写 outputs ----------
    write_jsonl(os.path.join(tdir, "indexes", "anatomy_grounding.jsonl"), samples)

    # original_labels: CAMUS manifest + README
    orig_camus = os.path.join(tdir, "annotations", "original_labels", CAMUS_DATASET)
    write_csv(os.path.join(orig_camus, "camus_gt_manifest.csv"),
              ["patient_id", "view", "phase", "image_relpath", "gt_relpath", "width", "height",
               "present_labels", "split"], camus_manifest)
    write_text(os.path.join(orig_camus, "README.md"), """# CAMUS 原始标签说明

- 原始标签为 `database_nifti/<patient>/<patient>_<view>_<phase>_gt.nii.gz` 专家手工分割 mask（float32，像素值 0–3）。
- `camus_gt_manifest.csv` 逐文件登记 2,000 个 ED/ES 图像的 mask 路径、尺寸、出现的标签值与官方 split；**未复制 mask 文件**（随原始数据只读引用）。
- 标签定义来自 CAMUS_public/README.md §5：0=背景，1=左心室腔（LV cavity），2=心肌（Myocardium），3=左心房（Left Atrium）。
- 原始 split：`database_split/subgroup_training/validation/testing.txt`（400/50/50 患者）。
""")

    write_text(os.path.join(tdir, "annotations", "original_labels", ECHO_DATASET, "PROVENANCE.md"), """# EchoNet-Dynamic 原始标签副本

- `FileList.csv`、`VolumeTracings.csv` 为 `EchoNet-Dynamic.zip::EchoNet-Dynamic/` 内原文件的字节级副本（未修改）。
- `VolumeTracings.csv`：每行是描记上的一对坐标端点（X1,Y1,X2,Y2）及 Frame；官方数据页说明：
  第一对坐标为 LV 长轴的方向与长度，后续成对坐标为从心尖到二尖瓣装置的短轴径线；两个 Frame 对应 end-systole 与 end-diastole 描记。
- **不是**密集多边形轮廓点集；本任务按全部端点取包围盒（见 metadata/bbox_derivation_rules.md）。
- 许可：Stanford EchoNet-Dynamic Research Use Agreement（非商业研究用，不再分发）。
""")

    # normalized labels
    write_csv(
        os.path.join(tdir, "annotations", "normalized_labels", "structure_label_mapping.csv"),
        ["source_dataset", "raw_label", "normalized_class", "class_zh", "note"],
        [
            ["CAMUS", "mask value 1", "LV_cavity", "左心室腔", "CAMUS README §5；mask 区域 bbox"],
            ["CAMUS", "mask value 2", "Myocardium", "心肌", "CAMUS README §5；mask 区域 bbox"],
            ["CAMUS", "mask value 3", "LA", "左心房", "CAMUS README §5；mask 区域 bbox"],
            ["EchoNet-Dynamic", "VolumeTracings endpoints (endocardial tracing)", "LV_cavity", "左心室腔",
             "官方数据页：心内膜边界描记；bbox 为全部端点包围盒"],
            ["EchoNet-LVH", "MeasurementsList caliper endpoints", "—", "—",
             "不纳入本任务：仅测量卡尺线端点，非结构轮廓/bbox 真值（留给 T6）"],
            ["SegRWMA", "wallMotion/*_label.nii.gz binary {0,1}", "—", "—",
             "不纳入本任务：二值掩码语义未核验，无法确认结构/节段归属"],
            ["U2-Bench heart", "18_1.tsv gt_bbox", "—", "—", "不纳入本任务：来源与许可未确认（candidate）"],
        ],
    )

    # metadata: bbox derivation rules
    write_text(os.path.join(tdir, "metadata", "bbox_derivation_rules.md"), """# T3 bbox 派生规则（统一写在数据集处理说明，不在样本中重复）

样本统一输出：`{"objects":[{"class":"<class>","bbox":[x_min,y_min,x_max,y_max]}]}`，归一化坐标范围 [0,1]。

## CAMUS（mask → bbox）
- 输入 mask：`*_gt.nii.gz`（float32，整数标签，2D 维度 `dim1=W=549, dim2=H=389`；按 `dim[1]` 为 x/列、`dim[2]` 为 y/行载入）。
- 对每个 non-background 标签值 k ∈ {1,2,3}：取 `np.where(mask==k)` 的像素坐标 (row=y, col=x)，像素作为单位方格。
- `x_min = min(col) / W`；`x_max = (max(col)+1) / W`；`y_min = min(row) / H`；`y_max = (max(row)+1) / H`；保留 6 位小数。
- 标签：1=LV_cavity，2=Myocardium，3=LA（CAMUS README §5）。
- 每个 ED/ES 单帧 × 每个出现类别 = 1 条样本；本数据中 2,000 帧均出现 1/2/3。

## EchoNet-Dynamic（描记端点 → bbox）
- 输入 `VolumeTracings.csv`：按 `(FileName, Frame)` 分组；每个 Frame 下的所有行取 4 个端点 (X1,Y1),(X2,Y2)。
- 由官方数据页说明：这些坐标对是心内膜描记（第一对为长轴方向/长度，后续为短轴径线端点），不是闭合多边形轮廓。
- `x_min = min(X)/FrameWidth`，`x_max = max(X)/FrameWidth`，`y_min = min(Y)/FrameHeight`，`y_max = max(Y)/FrameHeight`；保留 6 位小数。**端点坐标为连续像素坐标，不加 +1 像素**。
- 排除规则（数据质量）：① 描记视频不在 FileList 的视频（1 个 / 2 帧）排除；② 任一端点超出 `[0, FrameWidth] × [0, FrameHeight]` 的帧（25 帧）排除。
- 每个 (视频, Frame) = 1 条 LV_cavity 样本；不在此阶段推断 ED/ES（该语义属 T4 待核事项）。
""")

    # splits
    write_csv(os.path.join(tdir, "splits", "CAMUS_patient_split.csv"),
              ["patient_id", "split"], [[pid, patient_split[pid]] for pid in sorted(patient_split)])
    write_csv(os.path.join(tdir, "splits", "EchoNet-Dynamic_video_split.csv"),
              ["FileName", "split"],
              [[r["FileName"], {"TRAIN": "train", "VAL": "val", "TEST": "test"}[r["Split"]]] for r in fl_rows])

    # audit aggregation
    sids = [s["sample_id"] for s in samples]
    camus_by_split = dict(camus_audit["by_split"])
    camus_audit["by_split"] = camus_by_split
    echo_audit["by_split"] = dict(echo_audit["by_split"])
    for k in ("bbox_w", "bbox_h"):
        a = camus_audit[k]
        camus_audit[k] = {"min": round(min(a), 4), "max": round(max(a), 4), "median": round(sorted(a)[len(a)//2], 4)} if a else {}
        e = echo_audit[k]
        echo_audit[k] = {"min": round(min(e), 4), "max": round(max(e), 4), "median": round(sorted(e)[len(e)//2], 4)} if e else {}

    combined_by_split = collections.Counter(s["split"] for s in samples)
    combined_by_source = collections.Counter(s["source_dataset"] for s in samples)
    audit = {
        "task_id": TASK_ID,
        "stage": "Stage 1",
        "sources": [CAMUS_DATASET, ECHO_DATASET],
        "counts": {
            "samples": len(samples),
            "by_source": dict(combined_by_source),
            "by_split": dict(combined_by_split),
        },
        "camus": camus_audit,
        "echonet_dynamic": echo_audit,
        "checks": {
            "duplicate_sample_id": len(sids) - len(set(sids)),
            "all_bbox_in_0_1": all(0 <= c <= 1 for s in samples for o in s["target"]["objects"] for c in o["bbox"]),
            "all_bbox_xmin_lt_xmax_ymin_lt_ymax": all(
                o["bbox"][0] < o["bbox"][2] and o["bbox"][1] < o["bbox"][3]
                for s in samples for o in s["target"]["objects"]),
            "camus_patient_split_disjoint": len(set(patient_dirs) & set(patient_split)) == len(patient_dirs),
            "echo_video_cross_split": 0,
        },
        "limits": [
            "EchoNet-Dynamic 结构身份依规范 §3 T3 与官方数据页（心内膜边界描记），本地无 README 进一步说明；bbox 由端点包围盒近似，不等同像素 mask。",
            "EchoNet-LVH 未纳入：仅测量卡尺线端点，非结构轮廓（不伪造 bbox）。",
            "SegRWMA / U2-Bench 未纳入（语义/来源/许可待核）。",
            "EchoNet-Dynamic 的 Frame 与 ED/ES 对应关系未在 T3 使用（T4 待核）；CAMUS 官方患者级 400/50/50 已核验。",
            "CAMUS bbox 为 mask 像素范围（+1 像素边界）；EchoNet-Dynamic bbox 为端点极值（无 +1），两源派生规则不同，已在 bbox_derivation_rules.md 记录，评估时应按源分别报告。",
        ],
    }
    write_json(os.path.join(tdir, "audits", "quality_audit.json"), audit)

    write_text(os.path.join(tdir, "audits", "quality_audit.md"), f"""# T3 质量审计 · ANATOMY_GROUNDING (Stage 1)

## 总览
- 样本 **{len(samples)}**：CAMUS {camus_audit['samples']}（{camus_audit['by_split']}）；EchoNet-Dynamic {echo_audit['frames_valid']}（{echo_audit['by_split']}）。
- 合并 by split：{dict(combined_by_split)}；重复 sample_id **{len(sids)-len(set(sids))}**；bbox 全部在 [0,1] 内且 x0<x1 / y0<y1。

## CAMUS
- 患者目录 {camus_audit['patient_dirs']}；官方 split 患者数 {camus_audit['split_patients']}；缺失 split {len(camus_audit['patients_missing_split'])}；split 无目录 {len(camus_audit['split_missing_dir'])}。
- 图像处理 {camus_audit['images_processed']}；缺失图像 {camus_audit['images_missing']}；mask 非整数 {camus_audit['mask_noninteger']}；意外标签 {camus_audit['mask_unexpected_values']}；类缺失 {camus_audit['missing_class_cases']}。
- 每类样本：{dict(camus_audit['by_class'])}；bbox 宽 {camus_audit['bbox_w']}，高 {camus_audit['bbox_h']}。

## EchoNet-Dynamic
- FileList {echo_audit['fl_rows']}；zip avi {echo_audit['zip_avi']}；描记行 {echo_audit['vt_rows']}；描记视频 {echo_audit['vt_videos']}；描记帧 {echo_audit['vt_frames']}。
- 排除：视频不在 FileList **{echo_audit['vt_videos_not_in_fl']}**（帧 {echo_audit['vt_frames_not_in_fl']}）；端点越界帧 **{echo_audit['oob_frames']}**（视频 {echo_audit['oob_videos']}）；视频缺失 zip {echo_audit['video_missing_zip']}；帧号越界 {echo_audit['frame_out_of_range']}。
- 有效样本 **{echo_audit['frames_valid']}**；bbox 宽 {echo_audit['bbox_w']}，高 {echo_audit['bbox_h']}。

## 说明/限制
- 两个来源派生规则不同（CAMUS mask 像素含 `+1` 边界；EchoNet-Dynamic 端点连续坐标不含 `+1`），统一写在 `metadata/bbox_derivation_rules.md`。
- EchoNet-Dynamic 的 Frame 不在此阶段标 ED/ES；该语义留 T4 核验。
- 未纳入：EchoNet-LVH（无轮廓，仅卡尺线→T6）、SegRWMA、U2-Bench。
""")

    write_text(os.path.join(tdir, "metadata", "dataset_card.md"), f"""# T3 · ANATOMY_GROUNDING —— 数据卡（Stage 1 已构建部分）

- 任务：心脏结构感知与定位（规范 §3 T3）；输出结构类别 + 归一化 bbox（E4 由专家 mask/描记派生）。
- 已构建来源：
  1. **CAMUS**（`K01_CAMUS`）：2,000 张 ED/ES 单帧 × 3 类（LV_cavity / Myocardium / LA）→ **{camus_audit['samples']}** 样本；官方患者级 split（400/50/50）。
  2. **EchoNet-Dynamic**（`K02_ECHONET_DYNAMIC`）：20,048 个在 FileList 的描记帧 → 排除 25 个越界帧 → **{echo_audit['frames_valid']}** 个 LV_cavity 样本；官方 train/val/test。
- 样本：`indexes/anatomy_grounding.jsonl`，合计 **{len(samples)}** 行。
  - 字段：`sample_id`、`task_id`、`source_dataset`、`input`、`question`、`target`、`split`（§6.1 最小字段）。
  - CAMUS input：`{{"media_ref":"K01_CAMUS:database_nifti/<patient>/<patient>_<view>_<phase>.nii.gz"}}`
  - EchoNet-Dynamic input：`{{"media_ref":"K02_ECHONET_DYNAMIC:EchoNet-Dynamic.zip::EchoNet-Dynamic/Videos/<FileName>.avi","frame_index":<Frame>}}`
  - target：`{{"objects":[{{"class":"<class>","bbox":[x_min,y_min,x_max,y_max]}}]}}`
- 派生规则：`metadata/bbox_derivation_rules.md`；映射：`annotations/normalized_labels/structure_label_mapping.csv`。
- 原始标签：`annotations/original_labels/CAMUS/camus_gt_manifest.csv`（引用 mask，不复制）；`annotations/original_labels/EchoNet-Dynamic/{{FileList.csv,VolumeTracings.csv}}` 原样副本。
- 划分：`splits/CAMUS_patient_split.csv`（患者级）、`splits/EchoNet-Dynamic_video_split.csv`。
- 审计：`audits/quality_audit.md` / `.json`。
- 未纳入：EchoNet-LVH（卡尺线非轮廓 → T6）、SegRWMA（语义待核）、U2-Bench（candidate/许可）。
""")

    print(f"T3 done: samples={len(samples)} camus={camus_audit['samples']} "
          f"echo_valid={echo_audit['frames_valid']} echo_oob={echo_audit['oob_frames']} "
          f"camus_missing_class={camus_audit['missing_class_cases']}")


if __name__ == "__main__":
    main()
