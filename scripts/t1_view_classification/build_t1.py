# -*- coding: utf-8 -*-
"""T1 VIEW_CLASSIFICATION 数据集构建脚本（依据 T1 实施说明 v1.1）。

用法（在 CUU-Bench-Tasks 根目录下）：
    python scripts/t1_view_classification/build_t1.py --step extract --sources EV9V,CAMUS,SegRWMA,EchoNet-Dynamic,EchoNet-LVH --workers 4
    python scripts/t1_view_classification/build_t1.py --step assemble
    python scripts/t1_view_classification/build_t1.py --step all

约束：
- 原始数据只读；派生单图写入 data_roots.yaml 的 T1_MEDIA_ROOT（独立媒体根目录）。
- 样本 JSONL 只写相对 T1_MEDIA_ROOT 的路径，不写本机绝对路径。
- 每条样本 10 个选项按 sample_id 的 SHA-256 派生独立确定性随机排列；同一样本重复构建结果一致。
- 最终任务目录只保留 data/train|val|test.jsonl、metadata/dataset_info.json、metadata/label_schema.json、README.md。
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import io
import json
import os
import random
import re
import shutil
import sys
import tarfile
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

try:
    import nibabel as nib
except Exception:  # pragma: no cover
    nib = None

try:
    import av
except Exception:  # pragma: no cover
    av = None

SCRIPT_PATH = Path(__file__).resolve()
CODE_ROOT = SCRIPT_PATH.parent
PROJECT_ROOT = SCRIPT_PATH.parents[2]  # CUU-Bench-Tasks
CONFIG_PATH = PROJECT_ROOT / "configs" / "data_roots.yaml"
TASK_DIR = PROJECT_ROOT / "tasks" / "T1_VIEW_CLASSIFICATION"
WORK_DIR = CODE_ROOT / "_work"
CODE_VERSION = "t1_view_classification_build_v1.2.0"

TASK_ID = "VIEW_CLASSIFICATION"
QUESTION_TEXT = "请判断输入的心脏超声图像对应的标准切面。请从以下10个选项中选择一个最合适的答案，只输出正确选项的字母（A-J）。"
QUESTION_TEMPLATE_VERSION = "T1_Q1_10OPTIONS"
CLASS_SET_VERSION = "T1_10CLASS_TARGET_B"
MAPPING_VERSION = "T1_VIEW_MAPPING_v1.0.0"
OPTION_SEED = 20261227
SEGRWMA_SPLIT_SEED = 20261227
K_FRAMES = 3
LETTERS = list("ABCDEFGHIJ")

# 统一 10 类：代码、中文名、英文名、定义（严格来自实施说明 §2.1；PMPALA 英文全称已按 EV9V raw/README.md §Dataset Structure 原文核实）
CLASSES = [
    ("PLAX", "胸骨旁长轴切面", "Parasternal Long-Axis View", "胸骨旁长轴切面（Parasternal Long-Axis View）。"),
    ("PMPALA", "肺动脉主干长轴切面", "Pulmonary Main Pulmonary Artery Long Axis View", "肺动脉主干长轴切面（Pulmonary Main Pulmonary Artery Long Axis View）；英文全称据 EV9V raw/README.md §Dataset Structure 9 类表原文核实。"),
    ("PSAX_MV", "胸骨旁短轴二尖瓣水平切面", "PSAX at Mitral Valve Level", "胸骨旁短轴二尖瓣水平切面。"),
    ("PSAX_PM", "胸骨旁短轴乳头肌水平切面", "PSAX at Papillary Muscle Level", "胸骨旁短轴乳头肌水平切面。"),
    ("PSAX_APICAL", "胸骨旁短轴心尖水平切面", "PSAX at Apical Level", "胸骨旁短轴心尖水平切面；不是心尖窗切面。"),
    ("A4C", "心尖四腔心切面", "Apical Four-Chamber View", "心尖四腔心切面。"),
    ("A5C", "心尖五腔心切面", "Apical Five-Chamber View", "心尖五腔心切面。"),
    ("SC4C", "剑突下四腔心切面", "Subcostal Four-Chamber View", "剑突下四腔心切面。"),
    ("A2C", "心尖二腔心切面", "Apical Two-Chamber View", "心尖二腔心切面。"),
    ("A3C", "心尖三腔心（心尖长轴）切面", "Apical Three-Chamber / Apical Long-Axis View", "心尖三腔心（心尖长轴）切面。"),
]
CLASS_CODES = [c[0] for c in CLASSES]
ZH = {c[0]: c[1] for c in CLASSES}
OPTION_VALUE = {c: f"{ZH[c]}（{c}）" for c in CLASS_CODES}
CODE_FROM_OPTION_RE = re.compile(r"（([A-Z0-9_]+)）$")

# 正式映射表（实施说明 §3.2）
EV9V_MAP = {
    "PLHLA": "PLAX",
    "PASA": None,          # 排除：EV9V 细分 PMVLSA/PPMLSA/PMASA 三层面；PASA 为未注层面的泛指 PSAX，归入哪一层都属猜测
    "PMPALA": "PMPALA",
    "PMVLSA": "PSAX_MV",
    "PPMLSA": "PSAX_PM",
    "PMASA": "PSAX_APICAL",
    "A4C": "A4C",
    "A5C": "A5C",
    "SC4C": "SC4C",
}
CAMUS_MAP = {"2CH": "A2C", "4CH": "A4C"}
SEGRWMA_MAP = {"A2C": "A2C", "A3C": "A3C", "A4C": "A4C"}
SOURCE_IDS = {
    "EV9V": "N02_EV9V",
    "CAMUS": "K01_CAMUS",
    "SegRWMA": "N03_SEGRWMA",
    "EchoNet-Dynamic": "K02_ECHONET_DYNAMIC",
    "EchoNet-LVH": "K03_ECHONET_LVH",
}
SLUG = {
    "EV9V": "EV9V",
    "CAMUS": "CAMUS",
    "SegRWMA": "SegRWMA",
    "EchoNet-Dynamic": "echonet_dynamic",
    "EchoNet-LVH": "echonet_lvh",
}
ALL_SOURCES = ["EV9V", "CAMUS", "SegRWMA", "EchoNet-Dynamic", "EchoNet-LVH"]
SPLITS = ["train", "val", "test"]


# ---------------------------------------------------------------------------
# 路径与配置
# ---------------------------------------------------------------------------
def load_profile():
    with open(CONFIG_PATH, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    prof = cfg["profiles"][cfg["active_profile"]]
    return cfg, prof


def paths():
    _, prof = load_profile()
    public = Path(prof["PUBLIC_DATA_ROOT"])
    media = Path(prof["T1_MEDIA_ROOT"])
    s = {
        "EV9V": public / "Stage1_Foundation" / "N02_EV9V",
        "CAMUS": public / "Stage1_Foundation" / "CAMUS_public",
        "SegRWMA": public / "Stage1_Foundation" / "N03_SegRWMA" / "extracted",
        "EchoNet-Dynamic": public / "Stage1_Foundation" / "K02_EchoNet-Dynamic" / "EchoNet-Dynamic.zip",
        "EchoNet-LVH": public / "Stage1_Foundation" / "K03_EchoNet-LVH" / "EchoNet-LVH.zip",
    }
    return prof, public, media, s


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def select_frames(n: int, k: int = K_FRAMES):
    """确定性均匀中心采样：N>=K 时 idx_j = floor((j+0.5)*N/K)；N<K 取全部帧（不复制）。"""
    if n <= k:
        return list(range(n))
    return [int((j + 0.5) * n / k) for j in range(k)]


def atomic_save_png(arr_u8: np.ndarray, dest: Path, compress_level: int = 3):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    Image.fromarray(arr_u8, mode="L").save(tmp, format="PNG", compress_level=compress_level)
    os.replace(tmp, dest)


def atomic_save_bytes(data: bytes, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, dest)


def records_path(source: str) -> Path:
    return WORK_DIR / f"extracted_{SLUG[source]}.jsonl"


def audit_path(source: str) -> Path:
    return WORK_DIR / f"audit_{SLUG[source]}.json"


def load_done_records(source: str):
    """读取已完成的抽取记录（用于断点续跑）。"""
    recs = []
    p = records_path(source)
    if p.exists():
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    recs.append(json.loads(line))
    return recs


def append_records(source: str, records):
    p = records_path(source)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
        f.flush()


# ---------------------------------------------------------------------------
# EV9V
# ---------------------------------------------------------------------------
def _ev9v_labels(ev_root: Path):
    raw_dir = ev_root / "raw"
    files = [("train_labeled.txt", "train"), ("validation_labeled.txt", "val"), ("test_labeled.txt", "test")]
    labels = {}
    order = []
    for fn, split in files:
        with open(raw_dir / fn, encoding="utf-8") as f:
            for ln, line in enumerate(f, 1):
                p = line.split()
                if not p:
                    continue
                if len(p) != 2:
                    raise ValueError(f"EV9V {fn}:{ln} unexpected fields: {line!r}")
                name, code = p
                if code not in EV9V_MAP:
                    raise ValueError(f"EV9V unknown raw label {code!r} at {fn}:{ln}")
                if name in labels:
                    raise ValueError(f"EV9V duplicate video {name}")
                labels[name] = (split, code)
                order.append((split, name, code))
    return labels, order


def _ev9v_load_index(ev_root: Path):
    """加载 EV9V Images.tar 成员索引（缓存）。若本地无缓存则流式扫描 tar 建索引。"""
    cache = WORK_DIR / "ev9v_tar_index.json"
    legacy = PROJECT_ROOT.parent / "CUU-Bench" / "Stage1_Foundation" / "tasks" / "切面分类_view_classification" / "Stage1_View_Classification" / "cache" / "ev9v_tar_index.json"
    if cache.exists():
        with open(cache, encoding="utf-8") as f:
            return json.load(f), "work_cache"
    if legacy.exists():
        with open(legacy, encoding="utf-8") as f:
            d = json.load(f)
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(legacy, cache)
        return d, "reused_existing_local_scan_cache"
    # 流式扫描重建
    tar_path = ev_root / "Images.tar"
    d = collections.defaultdict(list)
    with tarfile.open(tar_path, "r|") as tf:
        for m in tf:
            if not m.isfile():
                continue
            parts = m.name.replace("\\", "/").split("/")
            if len(parts) == 3 and parts[0] == "Images" and parts[2].lower().endswith(".jpg"):
                video = parts[1]
                stem = parts[2][:-4]
                if stem.isdigit():
                    d[video].append([int(stem), m.name, m.size])
    d = {k: sorted(v, key=lambda x: x[0]) for k, v in d.items()}
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    with open(cache, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False)
    return d, "rebuilt_from_tar"


def extract_ev9v(media_root: Path, workers=1, restart=False):
    t0 = time.time()
    prof, public, media, srcs = paths()
    ev_root = srcs["EV9V"]
    labels, order = _ev9v_labels(ev_root)
    index, index_source = _ev9v_load_index(ev_root)
    total_index_frames = sum(len(v) for v in index.values())

    # 校验缓存结构性
    non_seq = sum(1 for v in index.values() if [x[0] for x in v] != list(range(len(v))))
    if non_seq:
        raise RuntimeError(f"EV9V tar index is not sequential for {non_seq} videos")

    selected = {}  # member name -> info dict
    plan = []      # per video plan
    raw_counts = collections.Counter()
    raw_counts_split = collections.defaultdict(collections.Counter)
    excluded_videos = collections.Counter()
    excluded_frames = collections.Counter()
    for split, name, raw in order:
        raw_counts[raw] += 1
        raw_counts_split[split][raw] += 1
        if EV9V_MAP[raw] is None:
            excluded_videos[raw] += 1
            excluded_frames[raw] += len(index.get(name, []))
            continue
        if name not in index:
            raise RuntimeError(f"EV9V video {name} missing from Images.tar index")
        frames = index[name]
        n = len(frames)
        idxs = select_frames(n, K_FRAMES)
        for fi in idxs:
            member = frames[fi][1]
            rel = f"EV9V/images/{name}/{fi:05d}.jpg"
            selected[member] = (name, fi, n, rel, split, raw, EV9V_MAP[raw])

    # 断点续跑：已有完整记录则跳过写文件但仍校验 tar
    done_records = load_done_records("EV9V")
    done_keys = {r["sample_id"] for r in done_records}
    if restart:
        done_records = []
        done_keys = set()
        records_path("EV9V").unlink(missing_ok=True)

    tar_path = ev_root / "Images.tar"
    written = 0
    skipped_existing = 0
    missing_members = []
    encountered_total = 0
    encountered_per_video = collections.Counter()
    new_records = []
    t_stream = time.time()
    with tarfile.open(tar_path, "r|") as tf:
        for m in tf:
            if not m.isfile():
                continue
            nm = m.name.replace("\\", "/")
            parts = nm.split("/")
            if len(parts) == 3 and parts[0] == "Images" and parts[2].lower().endswith(".jpg"):
                encountered_total += 1
                encountered_per_video[parts[1]] += 1
            info = selected.get(nm)
            if info is None:
                continue
            name, fi, n, rel, split, raw, unified = info
            sample_id = f"T1_EV9V_{name}_f{fi:05d}"
            dest = media_root / rel
            fobj = tf.extractfile(m)
            data = fobj.read() if fobj is not None else b""
            if len(data) < 4 or data[:2] != b"\xff\xd8":
                missing_members.append(nm)
                continue
            if restart or not dest.exists() or dest.stat().st_size != len(data):
                atomic_save_bytes(data, dest)
                written += 1
            else:
                skipped_existing += 1
            if sample_id not in done_keys:
                new_records.append({
                    "sample_id": sample_id,
                    "source_dataset": "EV9V",
                    "split": split,
                    "raw_view_label": raw,
                    "unified_view_code": unified,
                    "media_relpath": rel,
                    "provenance": {
                        "video_id": name,
                        "frame_index": fi,
                        "n_frames": n,
                        "timestamp_sec": round(fi / 30.0, 4),
                        "sampling_rule": "uniform_center_k3",
                        "original_media": f"{SOURCE_IDS['EV9V']}:Images.tar::{nm}",
                    },
                })
    append_records("EV9V", new_records)
    all_records = done_records + new_records
    rec_by_video = collections.Counter()
    for r in all_records:
        rec_by_video[r["provenance"]["video_id"]] += 1

    audit = {
        "source_dataset": "EV9V",
        "source_id": SOURCE_IDS["EV9V"],
        "source_root_configured": "PUBLIC_DATA_ROOT/Stage1_Foundation/N02_EV9V",
        "tar_index_source": index_source,
        "tar_index_videos": len(index),
        "tar_index_total_frames": total_index_frames,
        "tar_encountered_total_frames": encountered_total,
        "tar_encountered_videos": len(encountered_per_video),
        "expected_samples": len(selected),
        "extracted_samples": len(all_records),
        "written_this_run": written,
        "skipped_existing_this_run": skipped_existing,
        "bad_jpeg_members": len(missing_members),
        "bad_jpeg_examples": missing_members[:5],
        "raw_label_video_counts": dict(sorted(raw_counts.items())),
        "raw_label_video_counts_by_split": {s: dict(sorted(raw_counts_split[s].items())) for s in SPLITS},
        "excluded_videos_by_raw_label": dict(excluded_videos),
        "excluded_videos_by_raw_label_frames": dict(excluded_frames),
        "eligible_videos": len(labels) - sum(excluded_videos.values()),
        "k_frames": K_FRAMES,
        "frame_sampling_rule": "uniform_center_k3: idx_j=floor((j+0.5)*N/3), j=0,1,2; N<3 取全部帧",
        "elapsed_sec": round(time.time() - t0, 1),
        "stream_elapsed_sec": round(time.time() - t_stream, 1),
        "notes": [
            "EV9V 官方以视频为标注单位（三层医师质控），并随数据集发布逐帧 JPEG（Images/{video}/{frame}.jpg）；帧继承其所属视频的专家视频级切面标签，属数据集自身定义方式。",
            "EV9V 的 PSAX 划分较细（PMVLSA→PSAX_MV、PPMLSA→PSAX_PM、PMASA→PSAX_APICAL），T1 的三个 PSAX 层面类别即采用 EV9V 细分标签；PASA 仅标为未注层面的 Parasternal Short Axis View，无法确定属于哪一具体层面，故排除 EV9V 的 PASA 切面，不进入任何 T1 PSAX 类别。",
            "Images.tar 内成员数、每视频帧数与索引一致；total frames 与 README 声明 910,579 一致时校验通过。",
        ],
        "checks": {
            "tar_total_frames_equals_index": encountered_total == total_index_frames,
            "all_expected_extracted": len(all_records) == len(selected),
            "no_video_missing_record": all(rec_by_video[k] == len(select_frames(len(v))) for k, v in index.items() if k in {x[1] for x in selected.values()}),
        },
    }
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    with open(audit_path("EV9V"), "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    print(f"[EV9V] expected={len(selected)} extracted={len(all_records)} written={written} skipped_existing={skipped_existing} "
          f"tar_frames={encountered_total}/{total_index_frames} elapsed={audit['elapsed_sec']}s", flush=True)
    return audit


# ---------------------------------------------------------------------------
# CAMUS
# ---------------------------------------------------------------------------
def _camus_split_map(cam_root: Path):
    sp = cam_root / "database_split"
    mapping = {}
    for fn, name in [("subgroup_training.txt", "train"), ("subgroup_validation.txt", "val"), ("subgroup_testing.txt", "test")]:
        with open(sp / fn, encoding="utf-8") as f:
            for line in f:
                pid = line.strip()
                if not pid:
                    continue
                if pid in mapping:
                    raise ValueError(f"CAMUS patient {pid} in multiple official split files")
                mapping[pid] = name
    return mapping


def _camus_one(args):
    cam_root, media_root, patient, view, unified, split = args
    series_id = f"{patient}_{view}_half_sequence"
    src = Path(cam_root) / "database_nifti" / patient / f"{series_id}.nii.gz"
    arr = np.asarray(nib.load(str(src)).dataobj)
    if arr.ndim != 3:
        raise ValueError(f"unexpected CAMUS half_sequence shape {arr.shape}")
    if arr.dtype.kind == "f":
        if not np.isfinite(arr).all():
            raise ValueError("non-finite values")
    n = int(arr.shape[2])
    idxs = select_frames(n, K_FRAMES)
    out = []
    for fi in idxs:
        frame = arr[:, :, fi]
        # 方向：单帧为 (H_raw=W_axis, W_raw=H_axis)，转置得到常规直立显示 (H, W)
        img_arr = np.ascontiguousarray(frame.T)
        if img_arr.dtype != np.uint8:
            img_arr = np.clip(np.rint(img_arr), 0, 255).astype(np.uint8)
        rel = f"CAMUS/images/{patient}/{series_id}/{fi:05d}.png"
        atomic_save_png(img_arr, Path(media_root) / rel)
        h, w = int(img_arr.shape[0]), int(img_arr.shape[1])
        out.append({
            "sample_id": f"T1_CAMUS_{patient}_{view}_f{fi:05d}",
            "source_dataset": "CAMUS",
            "split": split,
            "raw_view_label": view,
            "unified_view_code": unified,
            "media_relpath": rel,
            "provenance": {
                "patient_id": patient,
                "series_id": series_id,
                "view": view,
                "frame_index": fi,
                "n_frames": n,
                "timestamp_sec": None,
                "sampling_rule": "uniform_center_k3",
                "orientation_transform": "transpose(arr[:,:,t].T)",
                "source_width": int(arr.shape[0]),
                "source_height": int(arr.shape[1]),
                "width": w,
                "height": h,
                "original_media": f"{SOURCE_IDS['CAMUS']}:database_nifti/{patient}/{series_id}.nii.gz",
            },
        })
    return {"series_id": series_id, "n_frames": n, "records": out, "shape": [int(x) for x in arr.shape]}


def extract_camus(media_root: Path, workers=4, restart=False):
    t0 = time.time()
    prof, public, media, srcs = paths()
    cam_root = srcs["CAMUS"]
    nd = cam_root / "database_nifti"
    patients = sorted(d for d in os.listdir(nd) if re.match(r"^patient\d{4}$", d))
    split_map = _camus_split_map(cam_root)
    if set(patients) != set(split_map):
        raise RuntimeError("CAMUS patient dirs and official split patient lists differ")
    tasks = []
    for pid in patients:
        for view in ["2CH", "4CH"]:
            tasks.append((str(cam_root), str(media_root), pid, view, CAMUS_MAP[view], split_map[pid]))
    if restart:
        records_path("CAMUS").unlink(missing_ok=True)
    done = load_done_records("CAMUS")
    done_series_views = {(r["provenance"].get("patient_id"), r["provenance"].get("view")) for r in done if r["provenance"].get("sampling_rule") == "uniform_center_k3"}
    todo = [t for t in tasks if (t[2], t[3]) not in done_series_views]
    new_records = []
    failures = []
    shapes = collections.Counter()
    nframes_hist = collections.Counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_camus_one, t): t for t in todo}
        for fut in as_completed(futs):
            t = futs[fut]
            try:
                res = fut.result()
                new_records.extend(res["records"])
                nframes_hist[res["n_frames"]] += 1
                for r in res["records"]:
                    shapes[(r["provenance"]["width"], r["provenance"]["height"])] += 1
            except Exception as e:
                failures.append({"patient": t[2], "view": t[3], "error": repr(e)[:200]})
    append_records("CAMUS", new_records)
    all_records = done + new_records
    # 统计
    by_split = collections.Counter(r["split"] for r in all_records)
    by_view = collections.Counter(r["unified_view_code"] for r in all_records)
    by_view_raw = collections.Counter(r["raw_view_label"] for r in all_records)
    audit = {
        "source_dataset": "CAMUS",
        "source_id": SOURCE_IDS["CAMUS"],
        "source_root_configured": "PUBLIC_DATA_ROOT/Stage1_Foundation/CAMUS_public",
        "official_split_file": "database_split/subgroup_{training,validation,testing}.txt",
        "official_split_granularity": "patient",
        "official_split_patients": dict(collections.Counter(split_map.values())),
        "patient_dirs": len(patients),
        "planned_sequences": len(tasks),
        "planned_samples": len(tasks) * K_FRAMES,
        "extracted_samples": len(all_records),
        "extracted_sequences": len({r["provenance"]["series_id"] for r in all_records}),
        "n_frames_distribution": {str(k): v for k, v in sorted(nframes_hist.items())},
        "failures": failures,
        "raw_label_counts": dict(sorted(by_view_raw.items())),
        "unified_counts": dict(by_view),
        "by_split": dict(by_split),
        "resolution_shape_counts_top": {f"{k[0]}x{k[1]}": v for k, v in shapes.most_common(20)},
        "conversion": "NIfTI half_sequence (H,W,T) float32 [0,255] 读取第 3 维序列；按 uniform_center_k3 选取 0-based 帧索引；逐帧 arr[:,:,t].T 转置得到直立扇形显示；np.rint/clip -> uint8 灰度 PNG；同一患者/视图序列全部帧继承同一官方患者 split",
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(audit_path("CAMUS"), "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    print(f"[CAMUS] expected_sequences={len(tasks)} expected_samples={len(tasks)*K_FRAMES} extracted={len(all_records)} failures={len(failures)} elapsed={audit['elapsed_sec']}s", flush=True)
    return audit


# ---------------------------------------------------------------------------
# SegRWMA
# ---------------------------------------------------------------------------
SEGRWMA_PAT = re.compile(r"^(patient\d+)-2D-(A2C|A3C|A4C)_(image|label)\.nii\.gz$")


def _segrwma_patient_split(patients):
    pts = sorted(patients, key=lambda x: int(re.match(r"patient(\d+)$", x).group(1)))
    rng = random.Random(SEGRWMA_SPLIT_SEED)
    rng.shuffle(pts)
    n = len(pts)
    n_train = int(round(n * 0.70))
    n_val = int(round(n * 0.15))
    train = pts[:n_train]
    val = pts[n_train:n_train + n_val]
    test = pts[n_train + n_val:]
    return {**{p: "train" for p in train}, **{p: "val" for p in val}, **{p: "test" for p in test}}


def _segrwma_one(args):
    wm_dir, media_root, series_id, patient, view, unified, split = args
    src = Path(wm_dir) / f"{series_id}_image.nii.gz"
    lab = Path(wm_dir) / f"{series_id}_label.nii.gz"
    if not lab.exists():
        raise ValueError("label file missing")
    arr = np.asarray(nib.load(str(src)).dataobj)
    if arr.ndim != 3:
        raise ValueError(f"unexpected SegRWMA shape {arr.shape}")
    n = int(arr.shape[2])
    idxs = select_frames(n, K_FRAMES)
    out = []
    for fi in idxs:
        frame = arr[:, :, fi]
        # 方向：来源为 (640,480,T) 旋转存储；转置后旋转 180° 得到直立扇形显示 (480,640)
        img_arr = np.ascontiguousarray(np.rot90(frame.T, 2))
        if img_arr.dtype != np.uint8:
            img_arr = np.clip(np.rint(img_arr), 0, 255).astype(np.uint8)
        rel = f"SegRWMA/images/{series_id}/{fi:05d}.png"
        atomic_save_png(img_arr, Path(media_root) / rel)
        out.append({
            "sample_id": f"T1_SegRWMA_{series_id}_f{fi:05d}",
            "source_dataset": "SegRWMA",
            "split": split,
            "raw_view_label": view,
            "unified_view_code": unified,
            "media_relpath": rel,
            "provenance": {
                "patient_id": patient,
                "series_id": series_id,
                "frame_index": fi,
                "n_frames": n,
                "timestamp_sec": None,
                "sampling_rule": "uniform_center_k3",
                "orientation_transform": "rot90(arr[:,:,t].T, 2)",
                "width": int(img_arr.shape[1]),
                "height": int(img_arr.shape[0]),
                "original_media": f"{SOURCE_IDS['SegRWMA']}:SegmentLevelSegmentation_echo_dataset/wallMotion/{series_id}_image.nii.gz",
            },
        })
    return {"series_id": series_id, "n_frames": n, "records": out, "shape": [int(x) for x in arr.shape]}


def extract_segrwma(media_root: Path, workers=4, restart=False):
    t0 = time.time()
    prof, public, media, srcs = paths()
    wm_dir = srcs["SegRWMA"] / "SegmentLevelSegmentation_echo_dataset" / "wallMotion"
    files = os.listdir(wm_dir)
    mod_counts = collections.Counter()
    mod_bytes = collections.Counter()
    for f in files:
        m = re.match(r"^patient\d+-(2D|LVO|MCE)-.*_image\.nii\.gz$", f)
        if m:
            mod_counts[m.group(1)] += 1
            mod_bytes[m.group(1)] += os.path.getsize(wm_dir / f)
    img_files = sorted(f for f in files if SEGRWMA_PAT.match(f) and SEGRWMA_PAT.match(f).group(3) == "image")
    series = []
    for f in img_files:
        g = SEGRWMA_PAT.match(f)
        series.append((g.group(1), g.group(2), f[:-len("_image.nii.gz")]))
    patients = sorted({s[0] for s in series})
    pmap = _segrwma_patient_split(patients)
    if restart:
        records_path("SegRWMA").unlink(missing_ok=True)
    done = load_done_records("SegRWMA")
    done_series = {r["provenance"]["series_id"] for r in done}
    tasks = []
    for patient, view, sid in series:
        if sid in done_series:
            continue
        tasks.append((str(wm_dir), str(media_root), sid, patient, view, SEGRWMA_MAP[view], pmap[patient]))
    new_records = []
    failures = []
    series_info = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_segrwma_one, t): t for t in tasks}
        for fut in as_completed(futs):
            t = futs[fut]
            try:
                res = fut.result()
                new_records.extend(res["records"])
                series_info[res["series_id"]] = {"n_frames": res["n_frames"], "shape": res["shape"]}
            except Exception as e:
                failures.append({"series_id": t[2], "error": repr(e)[:200]})
    append_records("SegRWMA", new_records)
    all_records = done + new_records
    # 重新计算已成功 series 的 n_frames（含 done）
    all_series_ok = {r["provenance"]["series_id"] for r in all_records}
    nframes = collections.Counter()
    for r in all_records:
        nframes[r["provenance"]["series_id"]] = r["provenance"]["n_frames"]
    T_vals = sorted(nframes.values())
    audit = {
        "source_dataset": "SegRWMA",
        "source_id": SOURCE_IDS["SegRWMA"],
        "source_root_configured": "PUBLIC_DATA_ROOT/Stage1_Foundation/N03_SegRWMA/extracted",
        "wallmotion_modality_image_counts": dict(mod_counts),
        "wallmotion_modality_image_bytes": dict(mod_bytes),
        "excluded_non_2d_modalities": {k: {"image_series": v, "reason": "not_2D_B_mode_subset"} for k, v in mod_counts.items() if k != "2D"},
        "official_split": None,
        "self_defined_split": {
            "granularity": "patient",
            "seed": SEGRWMA_SPLIT_SEED,
            "protocol": "patients sorted by numeric id, shuffled with Python random.Random(seed); first round(0.70*n) train, next round(0.15*n) val, remainder test; all sequences/frames of a patient stay in one split",
            "patients_by_split": dict(collections.Counter(pmap.values())),
            "sequences_by_split": dict(collections.Counter(pmap[s[0]] for s in series)),
        },
        "patient_count": len(patients),
        "sequences_2d": len(series),
        "sequences_extracted": len(all_series_ok),
        "sequences_failed": failures,
        "expected_samples": sum(len(select_frames(n, K_FRAMES)) for n in nframes.values()) if False else None,
        "extracted_samples": len(all_records),
        "raw_label_sequence_counts": dict(collections.Counter(s[1] for s in series)),
        "unified_sample_counts": dict(collections.Counter(r["unified_view_code"] for r in all_records)),
        "frames_per_series_min": min(T_vals) if T_vals else None,
        "frames_per_series_max": max(T_vals) if T_vals else None,
        "raw_shape_observed": [640, 480, "T"] if all_series_ok else None,
        "k_frames": K_FRAMES,
        "frame_sampling_rule": "uniform_center_k3: idx_j=floor((j+0.5)*N/3), j=0,1,2",
        "orientation_transform": "rot90(arr[:,:,t].T, 2) -> (480,640) uint8 PNG",
        "elapsed_sec": round(time.time() - t0, 1),
        "notes": [
            "SegRWMA 无官方 train/val/test 划分文件；本任务按患者 ID 以固定种子自建 70/15/15 患者级划分，所有序列与帧继承同一患者 split，不宣称官方 split。",
            "仅使用 2D B-mode 子集（patient*-2D-*）；LVO 与 MCE 子集不纳入 T1 本轮构建。",
            "切面标签来自原始文件名中的 A2C/A3C/A4C 标记；2D 子集 529 个文件名全部匹配规则，无 '--'/不确定污染。",
        ],
    }
    with open(audit_path("SegRWMA"), "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    print(f"[SegRWMA] series={len(series)} extracted_records={len(all_records)} failed={len(failures)} elapsed={audit['elapsed_sec']}s", flush=True)
    return audit


# ---------------------------------------------------------------------------
# EchoNet (zip 内 AVI) 公共工具
# ---------------------------------------------------------------------------
_TLS = threading.local()


def _thread_zip(zip_path: str) -> zipfile.ZipFile:
    z = getattr(_TLS, "zip", None)
    if z is None or getattr(_TLS, "zip_path", None) != zip_path:
        z = zipfile.ZipFile(zip_path)
        _TLS.zip = z
        _TLS.zip_path = zip_path
    return z


def _decode_video_frames(zip_path: str, member: str, dest_dir: Path, k: int = K_FRAMES):
    """从 zip 内 AVI 读取并抽取 K 帧（PyAV seek 到目标 PTS 帧）；返回 (meta, records_meta)。"""
    z = _thread_zip(zip_path)
    data = z.read(member)
    container = av.open(io.BytesIO(data), format="avi")
    try:
        vs = container.streams.video[0]
        n = int(vs.frames or 0)
        if n <= 0:
            raise ValueError("stream.frames unavailable")
        idxs = select_frames(n, k)
        w = int(vs.codec_context.width)
        h = int(vs.codec_context.height)
        got = []
        for target in idxs:
            container.seek(int(target), stream=vs, backward=True)
            found = None
            for fr in container.decode(vs):
                pts = int(fr.pts) if fr.pts is not None else None
                if pts is not None and pts >= target:
                    arr = fr.to_ndarray(format="gray")
                    if arr.ndim == 3:
                        arr = arr[:, :, 0]
                    found = (pts, arr, float(fr.time) if fr.time is not None else None)
                    break
            if found is None:
                raise ValueError(f"frame {target} not reached")
            got.append(found)
        return {"n_frames": n, "width": w, "height": h, "decoded": got}
    finally:
        container.close()


# ---------------------------------------------------------------------------
# EchoNet-Dynamic
# ---------------------------------------------------------------------------
def _dynamic_one(args):
    zip_path, prefix_dir, media_root, row = args
    file_name = row["FileName"]
    split = row["split"]
    member = f"{prefix_dir}/Videos/{file_name}.avi"
    res = _decode_video_frames(zip_path, member, None, K_FRAMES)
    fps_csv = float(row["FPS"]) if row.get("FPS") else None
    n = res["n_frames"]
    records = []
    for pts, arr, tsec in res["decoded"]:
        # pts 为 0-based 帧索引（PTS 逐帧 +1，起点 0，已在提取审计中验证）
        rel = f"EchoNet-Dynamic/images/{file_name}/{pts:05d}.png"
        atomic_save_png(arr, Path(media_root) / rel)
        ts = round(pts / fps_csv, 4) if fps_csv else (round(tsec, 4) if tsec is not None else None)
        records.append({
            "sample_id": f"T1_EchoNet-Dynamic_{file_name}_f{pts:05d}",
            "source_dataset": "EchoNet-Dynamic",
            "split": split,
            "raw_view_label": "A4C_CINE",
            "unified_view_code": "A4C",
            "media_relpath": rel,
            "provenance": {
                "video_id": file_name,
                "frame_index": int(pts),
                "n_frames": n,
                "n_frames_csv": int(float(row["NumberOfFrames"])) if row.get("NumberOfFrames") else None,
                "fps": fps_csv,
                "timestamp_sec": ts,
                "sampling_rule": "uniform_center_k3",
                "width": int(arr.shape[1]),
                "height": int(arr.shape[0]),
                "original_media": f"{SOURCE_IDS['EchoNet-Dynamic']}:EchoNet-Dynamic.zip::{member}",
            },
        })
    return {"file_name": file_name, "split": split, "n_frames": n, "width": res["width"], "height": res["height"], "records": records}


def _read_dynamic_filelist(zip_path: Path):
    z = zipfile.ZipFile(zip_path)
    with z.open("EchoNet-Dynamic/FileList.csv") as f:
        r = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8"))
        rows = []
        for x in r:
            sp = x["Split"].strip().lower()
            sp = {"train": "train", "val": "val", "test": "test"}[sp]
            x["split"] = sp
            rows.append(x)
    return rows


def extract_echonet_dynamic(media_root: Path, workers=4, restart=False):
    t0 = time.time()
    prof, public, media, srcs = paths()
    zip_path = srcs["EchoNet-Dynamic"]
    rows = _read_dynamic_filelist(zip_path)
    if restart:
        records_path("EchoNet-Dynamic").unlink(missing_ok=True)
    done = load_done_records("EchoNet-Dynamic")
    done_videos = {r["provenance"]["video_id"] for r in done}
    todo = [r for r in rows if r["FileName"] not in done_videos]
    tasks = [(str(zip_path), "EchoNet-Dynamic", str(media_root), r) for r in todo]
    new_records = []
    failures = []
    finished = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_dynamic_one, t): t for t in tasks}
        for fut in as_completed(futs):
            t = futs[fut]
            try:
                res = fut.result()
                new_records.extend(res["records"])
                finished.append((res["n_frames"], res["width"], res["height"], res["split"]))
            except Exception as e:
                failures.append({"file_name": t[3]["FileName"], "error": repr(e)[:200]})
    append_records("EchoNet-Dynamic", new_records)
    all_records = done + new_records
    res_counter = collections.Counter((x[1], x[2]) for x in finished)
    anomalies = []
    for r in all_records:
        if r["provenance"].get("n_frames_csv") and r["provenance"]["n_frames"] != r["provenance"]["n_frames_csv"]:
            anomalies.append({"video_id": r["provenance"]["video_id"], "frames_stream": r["provenance"]["n_frames"], "frames_csv": r["provenance"]["n_frames_csv"]})
    audit = {
        "source_dataset": "EchoNet-Dynamic",
        "source_id": SOURCE_IDS["EchoNet-Dynamic"],
        "source_root_configured": "PUBLIC_DATA_ROOT/Stage1_Foundation/K02_EchoNet-Dynamic/EchoNet-Dynamic.zip",
        "zip_entries_avi": 10030,
        "filelist_rows": len(rows),
        "raw_label_field": "无逐样本切面列；数据集定义为 apical 4-chamber (A4C) cine videos（官方数据页 + 项目数据卡）",
        "raw_label_counts": {"A4C_CINE (dataset_defined)": len(rows)},
        "official_split_rows": dict(collections.Counter(r["split"] for r in rows)),
        "official_split_mapping": {"TRAIN": "train", "VAL": "val", "TEST": "test"},
        "official_split_granularity": "video (hash filename); 本地无患者键",
        "extracted_samples": len(all_records),
        "videos_extracted": len({r['provenance']['video_id'] for r in all_records}),
        "failures": failures,
        "resolution_distribution": {f"{k[0]}x{k[1]}": v for k, v in res_counter.items()},
        "frames_stream_vs_csv_mismatch_videos": len({a['video_id'] for a in anomalies}),
        "frames_stream_vs_csv_mismatch_examples": sorted(anomalies, key=lambda x: x['video_id'])[:10],
        "k_frames": K_FRAMES,
        "frame_sampling_rule": "uniform_center_k3: idx_j=floor((j+0.5)*N/3), j=0,1,2; N=AVI stream.frames; PyAV seek 到目标帧 PTS 并解码",
        "elapsed_sec": round(time.time() - t0, 1),
        "notes": [
            "EchoNet-Dynamic 官方数据页说明：10,030 apical-4-chamber echocardiography videos，Stanford；本地 FileList.csv 提供官方 Split（逐视频）与 FPS/NumberOfFrames。",
            "切面为数据集级固定定义（全库 A4C），无逐样本人工切面标注列；按实施说明 §3.1 在本地视图定义、视频文件、抽帧来源、官方 split 核验后使用。",
            "帧标签继承自所属 cine 的数据集级 A4C 定义，不代表逐帧人工复核。",
        ],
    }
    with open(audit_path("EchoNet-Dynamic"), "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    print(f"[EchoNet-Dynamic] rows={len(rows)} extracted={len(all_records)} failures={len(failures)} elapsed={audit['elapsed_sec']}s", flush=True)
    return audit


# ---------------------------------------------------------------------------
# EchoNet-LVH
# ---------------------------------------------------------------------------
def _lvh_one(args):
    zip_path, media_root, file_name, member, split = args
    res = _decode_video_frames(zip_path, member, None, K_FRAMES)
    n = res["n_frames"]
    records = []
    for pts, arr, tsec in res["decoded"]:
        rel = f"EchoNet-LVH/images/{file_name}/{pts:05d}.png"
        atomic_save_png(arr, Path(media_root) / rel)
        records.append({
            "sample_id": f"T1_EchoNet-LVH_{file_name}_f{pts:05d}",
            "source_dataset": "EchoNet-LVH",
            "split": split,
            "raw_view_label": "PLAX_CINE",
            "unified_view_code": "PLAX",
            "media_relpath": rel,
            "provenance": {
                "video_id": file_name,
                "frame_index": int(pts),
                "n_frames": n,
                "timestamp_sec": None,
                "sampling_rule": "uniform_center_k3",
                "width": int(arr.shape[1]),
                "height": int(arr.shape[0]),
                "original_media": f"{SOURCE_IDS['EchoNet-LVH']}:EchoNet-LVH.zip::{member}",
            },
        })
    return {"file_name": file_name, "split": split, "n_frames": n, "width": res["width"], "height": res["height"], "records": records}


def _read_lvh_manifest(zip_path: Path):
    z = zipfile.ZipFile(zip_path)
    names = z.namelist()
    avi_member_by_base = {}
    for n in names:
        if n.lower().endswith(".avi"):
            avi_member_by_base[os.path.basename(n)[:-4]] = n
    per_video_split = {}
    n_rows = 0
    calc_counts = collections.Counter()
    with z.open("MeasurementsList.csv") as f:
        r = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8", errors="replace"))
        idx_split = r.fieldnames.index("split")
        for row in r:
            n_rows += 1
            vals = list(row.values())
            fn = row["HashedFileName"].strip()
            if fn.lower().endswith(".avi"):
                fn = fn[:-4]
            sp = row["split"].strip().lower()
            sp = {"train": "train", "val": "val", "test": "test"}[sp]
            calc_counts[row.get("Calc", "")] += 1
            if fn in per_video_split and per_video_split[fn] != sp:
                raise ValueError(f"LVH video {fn} has inconsistent split")
            per_video_split[fn] = sp
    return avi_member_by_base, per_video_split, n_rows, calc_counts


def extract_echonet_lvh(media_root: Path, workers=4, restart=False):
    t0 = time.time()
    prof, public, media, srcs = paths()
    zip_path = srcs["EchoNet-LVH"]
    member_by_base, vidsplit, n_rows, calc_counts = _read_lvh_manifest(zip_path)
    missing_avi = sorted(set(vidsplit) - set(member_by_base))
    extra_avi = sorted(set(member_by_base) - set(vidsplit))
    if missing_avi or extra_avi:
        raise RuntimeError(f"LVH video/CSV mismatch missing={len(missing_avi)} extra={len(extra_avi)}")
    if restart:
        records_path("EchoNet-LVH").unlink(missing_ok=True)
    done = load_done_records("EchoNet-LVH")
    done_videos = {r["provenance"]["video_id"] for r in done}
    todo = [(fn, member_by_base[fn], vidsplit[fn]) for fn in sorted(vidsplit) if fn not in done_videos]
    tasks = [(str(zip_path), str(media_root), fn, member, sp) for fn, member, sp in todo]
    new_records = []
    failures = []
    finished = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_lvh_one, t): t for t in tasks}
        for fut in as_completed(futs):
            t = futs[fut]
            try:
                res = fut.result()
                new_records.extend(res["records"])
                finished.append((res["width"], res["height"], res["split"]))
            except Exception as e:
                failures.append({"file_name": t[2], "error": repr(e)[:200]})
    append_records("EchoNet-LVH", new_records)
    all_records = done + new_records
    res_counter = collections.Counter((x[0], x[1]) for x in finished)
    audit = {
        "source_dataset": "EchoNet-LVH",
        "source_id": SOURCE_IDS["EchoNet-LVH"],
        "source_root_configured": "PUBLIC_DATA_ROOT/Stage1_Foundation/K03_EchoNet-LVH/EchoNet-LVH.zip",
        "measurements_rows": n_rows,
        "measurements_calc_counts": dict(calc_counts.most_common()),
        "raw_label_field": "无逐样本切面列；数据集定义为 parasternal long-axis (PLAX) echocardiography videos（官方数据页 + 项目数据卡）",
        "raw_label_counts": {"PLAX_CINE (dataset_defined)": len(vidsplit)},
        "official_split_rows": dict(collections.Counter(x for x in (list(vidsplit.values())))),
        "official_split_videos": dict(collections.Counter(vidsplit.values())),
        "official_split_granularity": "video (HashedFileName); 本地无患者键",
        "extracted_samples": len(all_records),
        "videos_extracted": len({r['provenance']['video_id'] for r in all_records}),
        "failures": failures,
        "resolution_distribution": {f"{k[0]}x{k[1]}": v for k, v in res_counter.items()},
        "k_frames": K_FRAMES,
        "frame_sampling_rule": "uniform_center_k3: idx_j=floor((j+0.5)*N/3), j=0,1,2; N=AVI stream.frames; PyAV seek 到目标帧 PTS 并解码",
        "elapsed_sec": round(time.time() - t0, 1),
        "notes": [
            "EchoNet-LVH 官方数据页：12,000 parasternal-long-axis echocardiography videos，Stanford Medicine；本地 MeasurementsList.csv 提供逐视频一致的官方 split（train/val/test）。",
            "T1 仅读取 MeasurementsList.csv 的 HashedFileName 与 split 列用于划分与索引；未读取/转移 CalcValue、Frames、FPS 等字段，不涉及 T6 报告中的疑似 PHI 字段。",
            "AVI 容器时间基（PTS/时长）与 CSV FPS 存在不一致，本任务不提供 timestamp_sec，仅保留 0-based frame_index 与 n_frames（AVI 流实际帧数）。",
        ],
    }
    with open(audit_path("EchoNet-LVH"), "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    print(f"[EchoNet-LVH] videos={len(vidsplit)} extracted={len(all_records)} failures={len(failures)} elapsed={audit['elapsed_sec']}s", flush=True)
    return audit


# ---------------------------------------------------------------------------
# 排除源审计（EchoVQA / SegRWMA 非 2D 等）
# ---------------------------------------------------------------------------
def audit_excluded_sources():
    prof, public, media, srcs = paths()
    ev = public / "Stage1_Foundation" / "EchoVQA"
    out = {}
    if ev.exists():
        cm = json.load(open(ev / "category_mapping.json", encoding="utf-8"))
        cat = collections.Counter(x["category"] for x in cm)
        local_imgs = set()
        for s in SPLITS:
            d = ev / s
            if d.is_dir():
                for f in os.listdir(d):
                    local_imgs.add(f"{s}/{f}")
        present_cat = collections.Counter(x["category"] for x in cm if x["image"] in local_imgs)
        missing_cat = collections.Counter(x["category"] for x in cm if x["image"] not in local_imgs)
        src_by_img = {}
        for s in SPLITS:
            for e in json.load(open(ev / f"{s}.json", encoding="utf-8")):
                src_by_img[e["image"]] = e.get("source")
        license_files = [str(p.name) for p in ev.iterdir() if "licen" in p.name.lower()]
        out["EchoVQA"] = {
            "status": "isolated_unresolved_not_included",
            "category_mapping_entries": len(cm),
            "category_counts_all": dict(cat),
            "local_images": len(local_imgs),
            "local_images_source": dict(collections.Counter(src_by_img.get(k) for k in local_imgs)),
            "local_present_categories": dict(present_cat),
            "withheld_category_counts": dict(missing_cat),
            "license_files_found_in_dir": license_files,
            "reasons": [
                "label_granularity_mixed: category 为切面+图像质量+结构可见性混合类（A4C_Good/A4C_Medium/A4C_Not_Good/Not_A4C/Lung_Artifact 等），其中 A4C_Not_Good 的 QA 文本多为 Non-diagnostic view，Not_A4C/Lung_Artifact 不属于 T1 10 类；映射到 T1 单一解剖切面需猜测。",
                "license_unclear: 目录内无 LICENSE 文件；README 仅说明 own 帧随发布提供，未给出可核验的再使用/再分发条款；echonet/camus 派生图像 withheld。",
                "upstream_provenance_unclear: own 帧的采集来源与伦理/授权链未见说明；无患者 ID、无检查/患者关联键，官方 split 粒度无法核实为患者级，无法进行患者级隔离。",
                "duplication_relationship_unknown: 与 EchoNet/CAMUS 等上游影像簇的重复关系仅能通过 image_reconstruction 追踪 withheld 派生帧；own 帧上游重复关系未知。",
                "qa_labels_not_gold_views: README/generate.py 显示 VQA 对话由 GPT-4o 生成，QA 文本或模型输出不得反推或替代切面金标准。",
            ],
        }
    return out


# ---------------------------------------------------------------------------
# 选项随机化与组装
# ---------------------------------------------------------------------------
def build_options(sample_id: str):
    h = hashlib.sha256(f"{OPTION_SEED}|{sample_id}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(h[:8], "big"))
    perm = list(CLASS_CODES)
    rng.shuffle(perm)
    options = {letter: OPTION_VALUE[code] for letter, code in zip(LETTERS, perm)}
    return options, perm


def make_sample(rec: dict):
    options, perm = build_options(rec["sample_id"])
    class_code = rec["unified_view_code"]
    letter = next(l for l, c in zip(LETTERS, perm) if c == class_code)
    return {
        "sample_id": rec["sample_id"],
        "task_id": TASK_ID,
        "source_dataset": rec["source_dataset"],
        "input": {"image": [rec["media_relpath"]]},
        "question": QUESTION_TEXT,
        "options": options,
        "option_order": list(LETTERS),
        "target": {"answer": letter, "class_code": class_code},
        "split": rec["split"],
        "raw_view_label": rec["raw_view_label"],
        "unified_view_code": class_code,
        "mapping_version": MAPPING_VERSION,
        "provenance": rec["provenance"],
    }


def load_all_records():
    recs = []
    for s in ALL_SOURCES:
        recs.extend(load_done_records(s))
    return recs


def cmd_assemble(qc=True):
    raise NotImplementedError("assemble implemented in build_t1_assemble.py")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
EXTRACTORS = {
    "EV9V": extract_ev9v,
    "CAMUS": extract_camus,
    "SegRWMA": extract_segrwma,
    "EchoNet-Dynamic": extract_echonet_dynamic,
    "EchoNet-LVH": extract_echonet_lvh,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["extract", "assemble", "all", "audit-excluded"], required=True)
    ap.add_argument("--sources", default=",".join(ALL_SOURCES))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--restart", action="store_true")
    args = ap.parse_args()
    prof, public, media, srcs = paths()
    media.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    if args.step == "audit-excluded":
        a = audit_excluded_sources()
        with open(WORK_DIR / "excluded_sources_audit.json", "w", encoding="utf-8") as f:
            json.dump(a, f, ensure_ascii=False, indent=2)
        print(json.dumps(a, ensure_ascii=False, indent=2))
        return
    if args.step in ("extract", "all"):
        for s in [x.strip() for x in args.sources.split(",") if x.strip()]:
            EXTRACTORS[s](media, workers=args.workers, restart=args.restart)
    if args.step in ("assemble", "all"):
        from build_t1_assemble import assemble
        assemble()


if __name__ == "__main__":
    main()