# -*- coding: utf-8 -*-
"""T1 VIEW_CLASSIFICATION 组装、统计、硬性 QC 与元数据写出。

由 build_t1.py --step assemble 调用；也可单独执行：
    python scripts/t1_view_classification/build_t1_assemble.py
"""
from __future__ import annotations

import collections
import concurrent.futures
import datetime
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path

from PIL import Image
import numpy as np

import build_t1 as B

TASK_DIR = B.TASK_DIR
DATA_DIR = TASK_DIR / "data"
META_DIR = TASK_DIR / "metadata"
README_PATH = TASK_DIR / "README.md"
ALLOWED_ROOT_ENTRIES = {"data", "metadata", "README.md"}


# ---------------------------------------------------------------------------
# 统计工具
# ---------------------------------------------------------------------------
def _zero_class():
    return {c: 0 for c in B.CLASS_CODES}


def _zero_letter():
    return {l: 0 for l in B.LETTERS}


def _class_letter_matrix(samples):
    m = {c: _zero_letter() for c in B.CLASS_CODES}
    for s in samples:
        m[s["target"]["class_code"]][s["target"]["answer"]] += 1
    return m


def _summarize_subset(samples):
    n = len(samples)
    by_class = _zero_class()
    by_source = collections.Counter()
    by_source_class = collections.defaultdict(_zero_class)
    by_letter = _zero_letter()
    for s in samples:
        c = s["target"]["class_code"]
        by_class[c] += 1
        src = s["source_dataset"]
        by_source[src] += 1
        by_source_class[src][c] += 1
        by_letter[s["target"]["answer"]] += 1
    return {
        "n_samples": n,
        "by_class": by_class,
        "by_class_ratio": {c: (round(by_class[c] / n, 6) if n else 0.0) for c in B.CLASS_CODES},
        "by_source": dict(sorted(by_source.items())),
        "by_source_class": {k: dict(v) for k, v in sorted(by_source_class.items())},
        "by_answer_letter": by_letter,
        "by_answer_letter_ratio": {l: (round(by_letter[l] / n, 6) if n else 0.0) for l in B.LETTERS},
        "class_x_answer_letter": _class_letter_matrix(samples),
    }


def _group_stats(samples):
    """统计视频/序列/患者等分组键数量。"""
    out = {}
    for src in B.ALL_SOURCES:
        ss = [s for s in samples if s["source_dataset"] == src]
        prov = [s["provenance"] for s in ss]
        videos = set()
        patients = set()
        for p in prov:
            if p.get("video_id"):
                videos.add(str(p["video_id"]))
            if p.get("series_id"):
                videos.add(str(p["series_id"]))
            if p.get("patient_id"):
                patients.add(str(p["patient_id"]))
        out[src] = {
            "samples": len(ss),
            "unique_videos_or_series": len(videos) if videos else None,
            "unique_patients_known": len(patients) if patients else None,
        }
    return out


# ---------------------------------------------------------------------------
# QC
# ---------------------------------------------------------------------------
ABS_PATH_RE = re.compile(r"^([A-Za-z]:[\\/]|/|\\\\)")


def _check_one_image(args):
    media_root_str, rel, expect_wh = args
    p = Path(media_root_str) / rel
    try:
        if not p.is_file():
            return (rel, "MISSING", None, None)
        with Image.open(p) as im:
            fmt = im.format
            w, h = im.size
            im.verify()
        # verify() 后需重新打开读取像素，确认真正可解码且非空
        with Image.open(p) as im:
            im.load()
            arr = im.convert("L").tobytes()
        if len(arr) != w * h or w <= 0 or h <= 0:
            return (rel, "EMPTY_OR_BADSIZE", (w, h), None)
        if expect_wh and (w, h) != tuple(expect_wh):
            return (rel, f"SIZE_MISMATCH_EXPECT_{expect_wh}", (w, h), fmt)
        hsh = hashlib.sha256(p.read_bytes()).hexdigest()
        return (rel, "OK", (w, h), hsh)
    except Exception as e:  # noqa
        return (rel, f"ERROR:{type(e).__name__}:{str(e)[:120]}", None, None)


IMAGE_QC_CACHE = B.WORK_DIR / "image_qc_cache.json"


def inspect_images(samples, media_root: Path):
    """逐图可读性、尺寸、灰度统计与 SHA-256；结果缓存到 _work/image_qc_cache.json（按 rel+size 复用）。"""
    cache = {}
    if IMAGE_QC_CACHE.exists():
        try:
            cache = json.load(open(IMAGE_QC_CACHE, encoding="utf-8"))
        except Exception:
            cache = {}
    pending = []
    rels = []
    for s in samples:
        rel = s["input"]["image"][0]
        if rel in rels:
            continue
        rels.append(rel)
        p = media_root / rel
        try:
            sz = p.stat().st_size
        except Exception:
            cache.pop(rel, None)
            pending.append(rel)
            continue
        c = cache.get(rel)
        if c and c.get("size") == sz and c.get("qc_status") == "OK":
            continue
        pending.append(rel)

    def _one(rel):
        p = media_root / rel
        try:
            with Image.open(p) as im:
                fmt = im.format
                w, h = im.size
                im.verify()
            with Image.open(p) as im:
                im.load()
                arr = np.asarray(im.convert("L"))
            if arr.ndim != 2 or arr.size == 0 or w <= 0 or h <= 0:
                return rel, {"qc_status": "EMPTY_OR_BADSIZE"}
            mn = int(arr.min()); mx = int(arr.max())
            std = float(arr.std())
            mean = float(arr.mean())
            hsh = hashlib.sha256(p.read_bytes()).hexdigest()
            c = {
                "qc_status": "OK", "format": fmt, "width": int(w), "height": int(h),
                "min": mn, "max": mx, "mean": round(mean, 4), "std": round(std, 4),
                "sha256": hsh, "size": int(p.stat().st_size),
            }
            # 保留像素值集合信息用于 blank 判定（全常数/近全黑）
            c["is_blank"] = bool(mx - mn <= 2 or std < 1.0 or mx < 5)
            return rel, c
        except Exception as e:  # noqa
            return rel, {"qc_status": f"ERROR:{type(e).__name__}:{str(e)[:120]}"}

    if pending:
        t0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            for rel, c in ex.map(_one, pending, chunksize=32):
                cache[rel] = c
        IMAGE_QC_CACHE.parent.mkdir(parents=True, exist_ok=True)
        tmp = IMAGE_QC_CACHE.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False)
        os.replace(tmp, IMAGE_QC_CACHE)
        print(f"inspect_images: newly inspected {len(pending)} in {round(time.time()-t0,1)}s; cached total {len(cache)}", flush=True)
    else:
        print(f"inspect_images: all {len(rels)} reused from cache", flush=True)
    info = {rel: cache[rel] for rel in rels if rel in cache}
    return info


def run_hard_checks(all_samples, media_root: Path, expected_counts: dict, img_info: dict):
    checks = []
    errors = []
    # 1. 基本字段与 schema
    required = {"sample_id", "task_id", "source_dataset", "input", "question", "options", "option_order", "target", "split"}
    schema_err = []
    id_set = set()
    dup_ids = 0
    allowed_prefixes = {s: f"{s}/images/" for s in B.ALL_SOURCES} if False else None
    allowed_source_prefix = {
        "EV9V": "EV9V/images/",
        "CAMUS": "CAMUS/images/",
        "SegRWMA": "SegRWMA/images/",
        "EchoNet-Dynamic": "EchoNet-Dynamic/images/",
        "EchoNet-LVH": "EchoNet-LVH/images/",
    }
    raw_label_ok = {
        "EV9V": {"PLHLA", "PMPALA", "PMVLSA", "PPMLSA", "PMASA", "A4C", "A5C", "SC4C"},
        "CAMUS": {"2CH", "4CH"},
        "SegRWMA": {"A2C", "A3C", "A4C"},
        "EchoNet-Dynamic": {"A4C_CINE"},
        "EchoNet-LVH": {"PLAX_CINE"},
    }
    for s in all_samples:
        sid = s.get("sample_id")
        if sid in id_set:
            dup_ids += 1
        id_set.add(sid)
        if not required.issubset(s.keys()):
            schema_err.append((sid, "missing_required_field"))
            continue
        if s["task_id"] != B.TASK_ID:
            schema_err.append((sid, "task_id"))
        if s["question"] != B.QUESTION_TEXT:
            schema_err.append((sid, "question_text"))
        imgs = s["input"].get("image")
        if not (isinstance(imgs, list) and len(imgs) == 1 and isinstance(imgs[0], str)):
            schema_err.append((sid, "input.image_shape"))
        else:
            rel = imgs[0]
            if ABS_PATH_RE.match(rel) or "\\" in rel or ".." in rel.split("/") or ":" in rel:
                schema_err.append((sid, "absolute_or_unsafe_path"))
            if not rel.startswith(allowed_source_prefix[s["source_dataset"]]):
                schema_err.append((sid, "path_prefix_mismatch"))
        if s["split"] not in B.SPLITS:
            schema_err.append((sid, "split_value"))
        opts = s["options"]
        order = s["option_order"]
        if not (isinstance(opts, dict) and set(opts.keys()) == set(B.LETTERS)):
            schema_err.append((sid, "options_keys"))
        if order != B.LETTERS:
            schema_err.append((sid, "option_order"))
        if isinstance(opts, dict) and set(opts.keys()) == set(B.LETTERS):
            codes = []
            for l in B.LETTERS:
                m = B.CODE_FROM_OPTION_RE.search(opts[l]) if isinstance(opts[l], str) else None
                if not m:
                    schema_err.append((sid, f"option_code_parse_{l}"))
                    continue
                code = m.group(1)
                codes.append(code)
                if opts[l] != B.OPTION_VALUE.get(code):
                    schema_err.append((sid, f"option_value_format_{l}"))
            if sorted(codes) != sorted(B.CLASS_CODES):
                schema_err.append((sid, "option_class_set"))
        tgt = s["target"]
        if tgt.get("answer") not in B.LETTERS:
            schema_err.append((sid, "target.answer"))
        if tgt.get("class_code") not in B.CLASS_CODES:
            schema_err.append((sid, "target.class_code"))
        if isinstance(opts, dict) and isinstance(opts.get(tgt.get("answer")), str):
            m = B.CODE_FROM_OPTION_RE.search(opts[tgt["answer"]])
            if not m or m.group(1) != tgt["class_code"]:
                schema_err.append((sid, "answer_class_mismatch"))
        if s.get("unified_view_code") != tgt.get("class_code"):
            schema_err.append((sid, "unified_view_code_mismatch"))
        if s.get("mapping_version") != B.MAPPING_VERSION:
            schema_err.append((sid, "mapping_version"))
        if s["source_dataset"] not in B.ALL_SOURCES:
            schema_err.append((sid, "source_dataset_value"))
        elif s.get("raw_view_label") not in raw_label_ok[s["source_dataset"]]:
            schema_err.append((sid, "raw_view_label_unexpected"))
        prov = s.get("provenance")
        if not isinstance(prov, dict) or not prov.get("original_media") or not prov.get("sampling_rule"):
            schema_err.append((sid, "provenance_missing"))
    checks.append({
        "check": "schema_and_option_consistency",
        "status": "PASS" if (not schema_err and dup_ids == 0) else "FAIL",
        "detail": f"samples={len(all_samples)}; schema_errors={len(schema_err)}; duplicate_sample_id={dup_ids}",
        "examples": schema_err[:5],
    })
    errors.extend(schema_err)

    # 2. 标签与来源检查
    no_psax_general = all(s["target"]["class_code"] != "PSAX_GENERAL" for s in all_samples)
    no_pasa = all(s.get("raw_view_label") != "PASA" for s in all_samples)
    no_coarse_psax = all(
        not (s["source_dataset"] == "EV9V" and s.get("raw_view_label") == "PASA") for s in all_samples
    )
    all_traceable = all(s.get("provenance", {}).get("original_media") for s in all_samples)
    checks.append({
        "check": "label_and_provenance",
        "status": "PASS" if (no_psax_general and no_pasa and no_coarse_psax and all_traceable) else "FAIL",
        "detail": f"PSAX_GENERAL_present={not no_psax_general}; EV9V_PASA_present={not no_pasa}; "
                  f"all_samples_have_original_media={all_traceable}",
    })

    # 3. 计数与来源审计一致性
    src_cnt = collections.Counter(s["source_dataset"] for s in all_samples)
    count_ok = all(src_cnt.get(k, 0) == expected_counts.get(k) for k in B.ALL_SOURCES)
    checks.append({
        "check": "counts_match_extraction_audits",
        "status": "PASS" if count_ok else "FAIL",
        "detail": {"samples_by_source": dict(src_cnt), "extraction_expected": expected_counts},
    })

    # 4. 图像可读性 + 路径解析 + 尺寸 + 哈希（来自 inspect_images 缓存）
    bad = []
    size_mismatch = []
    hashes = {}
    sizes = collections.Counter()
    fmts = collections.Counter()
    for s in all_samples:
        rel = s["input"]["image"][0]
        c = img_info.get(rel)
        if not c or c.get("qc_status") != "OK":
            bad.append((rel, c.get("qc_status") if c else "NOT_INSPECTED"))
            continue
        prov = s["provenance"]
        if "width" in prov and "height" in prov:
            if (c["width"], c["height"]) != (int(prov["width"]), int(prov["height"])):
                size_mismatch.append((rel, (c["width"], c["height"]), (prov["width"], prov["height"])))
        hashes[rel] = c["sha256"]
        sizes[(c["width"], c["height"])] += 1
        fmts[c["format"]] += 1
    checks.append({
        "check": "image_paths_exist_readable_nonempty",
        "status": "PASS" if (not bad and not size_mismatch) else "FAIL",
        "detail": f"checked={len(all_samples)}; bad={len(bad)}; size_mismatch={len(size_mismatch)}; "
                  f"formats={dict(fmts)}; distinct_pixel_sizes={len(sizes)}; "
                  f"top_sizes={ {f'{k[0]}x{k[1]}': v for k, v in sizes.most_common(8)} }",
        "examples": (bad + size_mismatch)[:10],
    })
    errors.extend(bad)
    errors.extend(size_mismatch)

    # 5. 分组不跨 split
    groups = collections.defaultdict(set)
    for s in all_samples:
        prov = s["provenance"]
        src = s["source_dataset"]
        if src == "CAMUS":
            key = ("patient", src, prov["patient_id"])
        elif src == "SegRWMA":
            key = ("patient", src, prov["patient_id"])
            g2 = ("series", src, prov["series_id"])
            groups[g2].add(s["split"])
        else:
            key = ("video", src, prov["video_id"])
        groups[key].add(s["split"])
    cross = [k for k, v in groups.items() if len(v) > 1]
    # EV9V exam-session proxy (timestamp prefix) audit
    ev_sessions = {}
    for s in all_samples:
        if s["source_dataset"] != "EV9V":
            continue
        vid = s["provenance"]["video_id"]
        sess = "_".join(vid.split("_")[:3])
        ev_sessions.setdefault(sess, set()).add(s["split"])
    ev_cross_sess = sum(1 for v in ev_sessions.values() if len(v) > 1)
    checks.append({
        "check": "group_split_leakage",
        "status": "PASS" if not cross else "FAIL",
        "detail": f"groups={len(groups)}; cross_split_groups={len(cross)}; "
                  f"EV9V_exam_session_proxy_groups={len(ev_sessions)}; EV9V_session_proxy_cross_split={ev_cross_sess}",
        "examples": [str(k) for k in cross[:5]],
    })
    if cross:
        errors.extend(str(k) for k in cross)

    # 6. 哈希去重审计（最终样本集内应无重复；上一阶段去重明细由 assemble 记录到 dataset_info）
    hash_groups = collections.defaultdict(list)
    for s in all_samples:
        rel = s["input"]["image"][0]
        h = hashes.get(rel)
        if h:
            hash_groups[h].append((s["split"], s["source_dataset"], s["sample_id"]))
    dup_groups = {h: v for h, v in hash_groups.items() if len(v) > 1}
    cross_split_dups = [v for v in dup_groups.values() if len({x[0] for x in v}) > 1]
    checks.append({
        "check": "exact_hash_duplicate_audit_after_dedup",
        "status": "PASS" if (not dup_groups and not cross_split_dups) else "WARN",
        "detail": f"unique_hashes={len(hash_groups)}; duplicate_hash_groups_remaining={len(dup_groups)}; "
                  f"cross_split_duplicate_groups_remaining={len(cross_split_dups)}",
        "duplicate_groups_examples": [[list(x) for x in v] for v in list(dup_groups.values())[:10]],
    })
    if dup_groups:
        errors.append(f"duplicate_hash_groups_remaining={len(dup_groups)}")

    # 7. 类别/选项位置非退化：按类别分别检查答案字母是否近似均匀（每类样本独立随机排列）
    letter_ok = True
    det = {}
    for sp in B.SPLITS:
        ss = [s for s in all_samples if s["split"] == sp]
        per_class = {}
        for c in B.CLASS_CODES:
            cc = collections.Counter(s["target"]["answer"] for s in ss if s["target"]["class_code"] == c)
            support = sum(cc.values())
            if support == 0:
                continue
            vals = [cc[l] for l in B.LETTERS]
            ratio = (max(vals) / min(vals)) if min(vals) > 0 else float("inf")
            per_class[c] = {"support": support, "min": min(vals), "max": max(vals), "max_over_min": round(ratio, 3)}
            # 样本量>=300 的类要求每个字母都出现且 max/min <= 1.8；小样本类（<300）仅要求非零字母数>=8（随机排列下小样本允许抽样波动）
            if support >= 300:
                if min(vals) == 0 or ratio > 1.8:
                    letter_ok = False
            else:
                if sum(1 for v in vals if v > 0) < 8:
                    letter_ok = False
        det[sp] = per_class
    checks.append({
        "check": "answer_position_distribution_sanity_per_class",
        "status": "PASS" if letter_ok else "WARN",
        "detail": det,
    })
    return checks, errors, hashes


# ---------------------------------------------------------------------------
# 元数据构建
# ---------------------------------------------------------------------------
def _read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


PSAX_REASON = {
    "fine_grained_source_dataset": "EV9V",
    "fine_grained_raw_to_unified": {"PMVLSA": "PSAX_MV", "PPMLSA": "PSAX_PM", "PMASA": "PSAX_APICAL"},
    "other_sources_with_psax_fine_labels": [],
    "note": "EV9V 的 PSAX 划分较细：PMVLSA（二尖瓣水平）→PSAX_MV、PPMLSA（乳头肌水平）→PSAX_PM、PMASA（心尖水平）→PSAX_APICAL；T1 的三个 PSAX 层面类别即采用 EV9V 的这套细分标签（EV9V 是本数据集唯一提供 PSAX 细分层面的来源，其余四个来源不含 PSAX 样本）。EV9V 同时保留的 PASA 仅标注为 Parasternal Short Axis View、未注明具体层面，无法确定属于上述哪一层面，不能猜测映射到任一层，也不另设 PSAX_GENERAL（闭集 10 类硬约束），因此排除 EV9V 的 PASA 切面（269 视频 / 37,248 帧）。",
    "counts_excluded": {"EV9V_PASA_videos": 269, "EV9V_PASA_frames": 37248},
}


def build_label_schema():
    classes = []
    for code, zh, en, definition in B.CLASSES:
        entry = {
            "code": code,
            "name_zh": zh,
            "name_en": en,
            "definition": definition,
            "option_value": B.OPTION_VALUE[code],
            "included": True,
        }
        if code == "PMPALA":
            entry["name_en_evidence"] = "EV9V raw/README.md §Dataset Structure 9 类表原文：PMPALA | Pulmonary Main Pulmonary Artery Long Axis View"
        classes.append(entry)
    mapping = [
        {"source_dataset": "EV9V", "raw_label": "PLHLA", "unified_code": "PLAX", "status": "mapped", "note": "EV9V raw/README.md: Parasternal Long Axis View"},
        {"source_dataset": "EV9V", "raw_label": "PASA", "unified_code": None, "status": "excluded", "reason_code": "psax_general_label_level_unspecified_in_ev9v_fine_taxonomy", "note": "EV9V 将 PSAX 细分为 PMVLSA/PPMLSA/PMASA 三个水平（即 T1 的 PSAX_MV/PSAX_PM/PSAX_APICAL，T1 采用 EV9V 这套细分标签）；PASA 仅标为 Parasternal Short Axis View、未注层面，无法确定属于哪一具体水平，不能猜测映射也不设 PSAX_GENERAL，故排除 EV9V 的 PASA 切面"},
        {"source_dataset": "EV9V", "raw_label": "PMPALA", "unified_code": "PMPALA", "status": "mapped", "note": "保留 EV9V 原始类别代码 PMPALA；英文全称 Pulmonary Main Pulmonary Artery Long Axis View（据 EV9V raw/README.md §Dataset Structure 9 类表原文核实）"},
        {"source_dataset": "EV9V", "raw_label": "PMVLSA", "unified_code": "PSAX_MV", "status": "mapped", "note": "EV9V 细分标签：Parasternal Short Axis View at Mitral Valve Level"},
        {"source_dataset": "EV9V", "raw_label": "PPMLSA", "unified_code": "PSAX_PM", "status": "mapped", "note": "EV9V 细分标签：Parasternal Short Axis View at Papillary Muscle Level"},
        {"source_dataset": "EV9V", "raw_label": "PMASA", "unified_code": "PSAX_APICAL", "status": "mapped", "note": "EV9V 细分标签：Parasternal Short Axis View at Apical Level"},
        {"source_dataset": "EV9V", "raw_label": "A4C", "unified_code": "A4C", "status": "mapped"},
        {"source_dataset": "EV9V", "raw_label": "A5C", "unified_code": "A5C", "status": "mapped"},
        {"source_dataset": "EV9V", "raw_label": "SC4C", "unified_code": "SC4C", "status": "mapped"},
        {"source_dataset": "CAMUS", "raw_label": "2CH", "unified_code": "A2C", "status": "mapped", "note": "文件名/官方 README: apical 2-chamber"},
        {"source_dataset": "CAMUS", "raw_label": "4CH", "unified_code": "A4C", "status": "mapped", "note": "文件名/官方 README: apical 4-chamber"},
        {"source_dataset": "SegRWMA", "raw_label": "A2C", "unified_code": "A2C", "status": "mapped", "note": "仅 2D B-mode 子集；文件名视图标记"},
        {"source_dataset": "SegRWMA", "raw_label": "A3C", "unified_code": "A3C", "status": "mapped"},
        {"source_dataset": "SegRWMA", "raw_label": "A4C", "unified_code": "A4C", "status": "mapped"},
        {"source_dataset": "EchoNet-Dynamic", "raw_label": "A4C_CINE", "unified_code": "A4C", "status": "mapped_dataset_defined", "note": "官方数据页：全库 10,030 条 apical-4-chamber cine；无逐样本切面列"},
        {"source_dataset": "EchoNet-LVH", "raw_label": "PLAX_CINE", "unified_code": "PLAX", "status": "mapped_dataset_defined", "note": "官方数据页：全库 12,000 条 parasternal-long-axis cine；无逐样本切面列"},
        {"source_dataset": "EchoVQA", "raw_label": "A4C_Good/A4C_Medium/A4C_Not_Good/Not_A4C/Lung_Artifact/A2C_Good/A4C_No_*", "unified_code": None, "status": "isolated_unresolved", "reason_code": "mixed_view_quality_labels_license_unclear_upstream_unclear", "note": "逐样本审计未通过：标签为切面+质量+结构可见性混合类；无 LICENSE；own 上游/患者键不明；不得从 QA 文本或模型输出反推切面"},
    ]
    psax_reason = PSAX_REASON
    return {
        "label_schema_version": "T1_LABEL_SCHEMA_v1.1.0",
        "class_set_version": B.CLASS_SET_VERSION,
        "mapping_version": B.MAPPING_VERSION,
        "task_id": B.TASK_ID,
        "n_classes": len(B.CLASS_CODES),
        "classes": classes,
        "class_codes_ordered": B.CLASS_CODES,
        "option_configuration": {
            "letters": B.LETTERS,
            "option_value_format": "中文切面名称（CLASS_CODE）",
            "option_value_examples": B.OPTION_VALUE,
            "per_sample_options": "每条样本完整包含全部 10 个候选类别，不删除干扰项",
            "per_sample_randomization": True,
            "option_randomization_seed": B.OPTION_SEED,
            "option_randomization_rule": "rng = Python random.Random(int.from_bytes(sha256(f'{seed}|{sample_id}').digest()[:8], 'big')); perm = shuffled(10 classes); options = {A-J: 中文名（代码）}; target.answer = 位置(target.class_code)",
            "render_rule": "按 option_order 渲染 A-J；options[target.answer] 解析出的 CLASS_CODE 必须等于 target.class_code",
        },
        "raw_to_unified_mapping": mapping,
        "psax_label_source_and_exclusion_reason": psax_reason,
        "excluded_categories_not_allowed": [
            {"code": "PSAX_GENERAL", "status": "forbidden", "note": "明确不包含；T1 的 PSAX 三层面类别采用 EV9V 细分标签（PMVLSA→PSAX_MV、PPMLSA→PSAX_PM、PMASA→PSAX_APICAL）；EV9V 中未注层面的泛指 PASA 切面无法归入具体层面，直接排除，不设 PSAX_GENERAL"}
        ],
        "source_full_name_notes": {
            "PLAX": "Parasternal Long-Axis View",
            "PMPALA": "Pulmonary Main Pulmonary Artery Long Axis View（已按 EV9V raw/README.md §Dataset Structure 原文核实；统一代码保留 EV9V 原始代码 PMPALA）",
            "PSAX_MV": "PSAX at Mitral Valve Level（原始出处：EV9V PMVLSA，Parasternal Short Axis View at Mitral Valve Level）",
            "PSAX_PM": "PSAX at Papillary Muscle Level（原始出处：EV9V PPMLSA，Parasternal Short Axis View at Papillary Muscle Level）",
            "PSAX_APICAL": "PSAX at Apical Level（原始出处：EV9V PMASA，Parasternal Short Axis View at Apical Level）；不是心尖窗切面",
            "A4C": "Apical Four-Chamber View",
            "A5C": "Apical Five-Chamber View",
            "SC4C": "Subcostal Four-Chamber View",
            "A2C": "Apical Two-Chamber View",
            "A3C": "Apical Three-Chamber / Apical Long-Axis View",
        },
    }


def build_source_meta(audits, excluded_audit, samples):
    prof, public, media, srcs = B.paths()
    # 逐源附加许可/数据卡信息（人工核验自本地 README/官方数据页，2026-12-27）
    extra = {
        "EV9V": {
            "dataset_name": "EV9V (Echocardiographic View 9 Varieties)",
            "local_version": "本地 Images.tar + Videos.tar + raw/*_labeled.txt（README 声明 5,138 视频 / 910,579 帧 / 9 类 / 703 患者）",
            "data_card_path": "PUBLIC_DATA_ROOT/Stage1_Foundation/N02_EV9V/raw/README.md",
            "local_data_card_read": True,
            "official_homepage": "https://huggingface.co/datasets/bgx666/EV9V",
            "license": "CC BY 4.0",
            "license_summary": "本地 raw/README.md 标注 license: cc-by-4.0；需按 CC BY 4.0 署名",
            "label_file": "raw/train_labeled.txt, raw/validation_labeled.txt, raw/test_labeled.txt（每行: {video_name} {VIEW_CODE}）",
            "label_field": "空白分隔第二列 VIEW_CODE（视频级专家标签，三层医师质控）",
            "media_to_label_key": "video_name = Images.tar 内 Images/<video_name>/<frame>.jpg 的目录名 = 标签文件第一列 = Videos.tar 内 mp4 基名",
            "frame_derivation": "数据集官方随库发布逐帧 JPEG（FFmpeg 抽取并 resize 至 320×240）；本任务从 Images.tar 中按 video_name 关联标签，按 uniform_center_k3 选取 0-based 帧索引 floor((j+0.5)*N/3)，原 JPEG 字节直接复制，不重编码",
            "official_split": "raw/{train_labeled,validation_labeled,test_labeled}.txt → train 3,683 / val 567 / test 888 视频",
            "official_split_granularity_claimed": "patient（README 称 504/72/127 patients；本地标签无患者键，无法独立复核）",
            "patient_id_recoverable": False,
            "patient_id_note": "本地标签/文件名不含可验证患者 ID；文件名前 3 段为检查会话时间戳（exam session proxy）",
            "view_definition_evidence": "raw/README.md §Dataset Structure 9 类表（英文名原文）",
            "access_status": "本地可用（tar 只读流式访问）",
        },
        "CAMUS": {
            "dataset_name": "CAMUS (Cardiac Acquisitions for Multi-structure Ultrasound Segmentation)",
            "local_version": "本地 500 患者 database_nifti（1,000 条 half_sequence 多帧序列 + 2,000 ED/ES 单帧 + gt + cfg）+ database_split（400/50/50）",
            "data_card_path": "PUBLIC_DATA_ROOT/Stage1_Foundation/CAMUS_public/README.md + database_split/LICENSE_TERMS.md",
            "local_data_card_read": True,
            "official_homepage": "https://www.creatis.insa-lyon.fr/Challenge/camus/databases.html",
            "license": "CC BY-NC-SA 4.0（本地 LICENSE_TERMS.md；仅限研究用途，使用前须接受原平台条款）",
            "license_summary": "非商业研究用途；须引用 Leclerc et al., IEEE TMI 2019；需接受 CREATIS 平台条款",
            "label_file": "database_nifti/patientXXXX/patientXXXX_{2CH,4CH}_half_sequence.nii.gz 文件名 view token（2CH/4CH）+ 官方 README §3 视图约定",
            "label_field": "view: 文件名中的 2CH/4CH（与 ED/ES 静态帧共用同一视图标签；T1 本轮从 half_sequence 序列抽帧）",
            "media_to_label_key": "patientXXXX 目录 + 文件名 {patient}_{view}_half_sequence.nii.gz（half_sequence=从 ED 到 ES 的多帧收缩期序列；无 _gt 后缀=超声图像；_gt=逐帧专家分割）",
            "frame_derivation": "NIfTI half_sequence 为 3D (H,W,T) float32 强度 [0,255]（第 3 维为帧，T=10–42）；按 uniform_center_k3 取 0-based 帧索引 floor((j+0.5)*T/3)；逐帧 arr[:,:,t].T 转置得到直立扇形显示 → np.rint/clip → uint8 PNG；同一患者/视图序列的全部帧继承同一官方患者 split，ED/ES 静态帧不单独纳入",
            "official_split": "database_split/subgroup_{training,validation,testing}.txt → 400/50/50 患者",
            "official_split_granularity": "patient",
            "patient_id_recoverable": True,
            "view_definition_evidence": "README §3 View（2CH=apical 2-chamber view, 4CH=apical 4-chamber view）与 §3 文件说明（half_sequence 为 ED→ES 多帧序列）",
            "access_status": "本地可用（已解压，1,000 条 half_sequence 全部解码成功，3,000 帧零失败）",
        },
        "SegRWMA": {
            "dataset_name": "SegRWMA (Segment-level Assessment of Regional Wall Motion Abnormality from Echocardiography Images)",
            "local_version": "本地 extracted/.../wallMotion：198 患者，2D 529 序列 + LVO 567 + MCE 568 对 NIfTI（含 6 个非 2D 异常命名文件）",
            "data_card_path": "PUBLIC_DATA_ROOT/Stage1_Foundation/N03_SegRWMA/extracted/SegmentLevelSegmentation_echo_dataset/wall_motion_gt.xlsx + 项目 docs/source_registry.csv",
            "local_data_card_read": True,
            "official_homepage": "https://github.com/XiaoweiXu/Segment-level-Assessment-of-Regional-Wall-Motion-Abnormality-from-Echocardiography-Images",
            "license": "CC BY-NC 4.0（下载清单，另见 Kaggle 条款）；仅限非商业研究",
            "license_summary": "非商业研究用途；按 CC BY-NC 4.0 署名",
            "label_file": "wallMotion/patient{N}-2D-{A2C,A3C,A4C}_image.nii.gz 文件名视图 token；配套 *_label.nii.gz 为二值分割掩码（T1 不使用，仅核验存在与形状一致）",
            "label_field": "文件名第 3 段视图标记 A2C/A3C/A4C（2D B-mode 子集）",
            "media_to_label_key": "文件名 patient{N}-2D-{view}_image.nii.gz；patient{N} 为患者键",
            "frame_derivation": "NIfTI 序列 arr(H=640,W=480,T) uint8 3D 体（H,W,T axis order）→ 按 uniform_center_k3 取 0-based 第 3 维帧索引 → rot90(arr[:,:,t].T, 2) → uint8 PNG 640×480；同一序列所有帧继承同一患者 split",
            "official_split": None,
            "official_split_note": "未在本地数据包中发现官方 train/val/test 划分文件；本任务按患者 ID 以固定种子自建患者级 70/15/15 划分（非官方 split）",
            "official_split_granularity": "none (self-defined patient-level split used)",
            "patient_id_recoverable": True,
            "view_definition_evidence": "原始文件名视图标记 A2C/A3C/A4C；发布数据集定义为三个心尖切面（A2C/A3C/A4C）",
            "access_status": "本地可用（已解压；2D 子集 529 序列全部读取成功）",
        },
        "EchoNet-Dynamic": {
            "dataset_name": "EchoNet-Dynamic",
            "local_version": "本地 EchoNet-Dynamic.zip（7.04 GB；10,030 AVI 112×112；FileList.csv 10,030 行；VolumeTracings.csv 425,010 行）",
            "data_card_path": "zip 内 EchoNet-Dynamic/FileList.csv；本地无随包 README；官方数据页 https://echonet.github.io/dynamic/ （2026-12-27 访问核对）",
            "local_data_card_read": True,
            "official_homepage": "https://echonet.github.io/dynamic/",
            "license": "Stanford University School of Medicine EchoNet-Dynamic Dataset Research Use Agreement（需注册接受协议；本地已有 zip）",
            "license_summary": "Stanford 研究使用协议；不得再分发；仅研究用途",
            "label_file": "无逐样本切面列；FileList.csv 字段 FileName,EF,ESV,EDV,FrameHeight,FrameWidth,FPS,NumberOfFrames,Split",
            "label_field": "数据集级固定切面定义（官方数据页：10,030 apical-4-chamber echocardiography videos）；split 字段为官方划分",
            "media_to_label_key": "FileList.FileName = Videos/<FileName>.avi 基名；Split ∈ {TRAIN,VAL,TEST}",
            "frame_derivation": "AVI 内 MJPEG 帧，PyAV 解码为 gray ndarray；N=AVI stream.frames（与 FileList.NumberOfFrames 10,030/10,030 一致）；按 uniform_center_k3 取帧索引，container.seek(pts=target) 后解码到 PTS≥target 的帧；保存为 uint8 PNG（112×112）",
            "official_split": "FileList.Split → TRAIN 7,465 / VAL 1,288 / TEST 1,277 视频",
            "official_split_granularity": "video (hashed FileName)；本地无患者键",
            "patient_id_recoverable": False,
            "view_definition_evidence": "官方数据页（2026-12-27 访问）：'10,030 apical-4-chamber echocardiography videos'；项目数据卡/审计报告一致；无逐样本切面标注列（数据集定义级证据）",
            "access_status": "本地可用（zip 只读访问，10,030 视频全部解码成功）",
        },
        "EchoNet-LVH": {
            "dataset_name": "EchoNet-LVH",
            "local_version": "本地 EchoNet-LVH.zip（73.79 GB；12,000 AVI；MeasurementsList.csv 46,699 行）",
            "data_card_path": "zip 内 MeasurementsList.csv；本地无随包 README；官方数据页 https://echonet.github.io/lvh/ （2026-12-27 访问核对）",
            "local_data_card_read": True,
            "official_homepage": "https://echonet.github.io/lvh/",
            "license": "Stanford University School of Medicine EchoNet-LVH Dataset Research Use Agreement（需注册接受协议）",
            "license_summary": "Stanford 研究使用协议；不得再分发；仅研究用途",
            "label_file": "无逐样本切面列；MeasurementsList.csv 字段 HashedFileName,Calc,CalcValue,Frame,X1,X2,Y1,Y2,Frames,FPS,Width,Height,split",
            "label_field": "数据集级固定切面定义（官方数据页：12,000 parasternal-long-axis echocardiography videos）；split 字段为官方划分",
            "media_to_label_key": "MeasurementsList.HashedFileName = zip 内 Batch{1..4}/<HashedFileName>.avi 基名；每视频所有行 split 唯一一致",
            "frame_derivation": "AVI 内 MJPEG 帧，PyAV 解码为 gray ndarray；N=AVI stream.frames；按 uniform_center_k3 取帧索引，container.seek(pts=target) 解码；保存为 uint8 PNG（原始分辨率 1024×768 / 800×600 / 512×384 等不缩放）",
            "official_split": "MeasurementsList.split（逐视频一致）→ train 10,490 / val 1,167 / test 343 视频",
            "official_split_granularity": "video (HashedFileName)；本地无患者键",
            "patient_id_recoverable": False,
            "view_definition_evidence": "官方数据页（2026-12-27 访问）：'12,000 parasternal-long-axis echocardiography videos'；项目数据卡一致；无逐样本切面标注列（数据集定义级证据）",
            "access_status": "本地可用（zip 只读访问，12,000 视频全部解码成功）",
            "phi_note": "T1 仅读取 HashedFileName 与 split 两列用于索引与划分；未读取/写入 CalcValue/Frames/FPS 等列（T6 曾记录 12 行 Frames 疑似 PHI、37 行 FPS 空）；本任务产物不包含任何 PHI 字段值。",
        },
    }
    out = {}
    for s in B.ALL_SOURCES:
        a = dict(audits.get(s, {}))
        e = dict(extra.get(s, {}))
        # 只保留通用审计摘要字段，去掉中间细节
        for k in ["source_dataset", "source_id", "source_root_configured", "extracted_samples"]:
            if k in a:
                e.setdefault(k, a[k])
        e["extraction_audit"] = a
        # 添加最终样本统计
        ss = [x for x in samples if x["source_dataset"] == s]
        e["final_samples"] = len(ss)
        e["final_samples_by_split"] = dict(collections.Counter(x["split"] for x in ss))
        e["final_samples_by_class"] = dict(collections.Counter(x["unified_view_code"] for x in ss))
        out[s] = e
    return out


README_TEMPLATE = """# T1 · VIEW_CLASSIFICATION 标准切面识别数据集

> **任务**：心脏超声单张图像 10 类精细标准切面分类（闭集、单图、固定问题 + 10 候选选项，模型只输出正确选项字母 A–J）。
> **上位规范**：`心脏超声统一QA_VQA任务定义与标注规范_v0.4.7.md`；任务级实施说明：`T1_标准切面识别数据集构建实施说明_v1.1.md`（已归档至 `CUU-Bench-Tasks/docs/`）。
> **构建版本**：`{code_version}` · **构建时间**：{build_ts} · **mapping_version**：`{mapping_version}` · **class_set_version**：`{class_set_version}`

## 1. 目录结构（最终交付仅包含以下内容）

```text
T1_VIEW_CLASSIFICATION/
├── data/
│   ├── train.jsonl
│   ├── val.jsonl
│   └── test.jsonl
├── metadata/
│   ├── dataset_info.json
│   └── label_schema.json
└── README.md
```

原始图像不存放在本目录，由独立媒体根目录 `T1_MEDIA_ROOT` 提供（见 §2）。

## 2. 路径配置

- 样本 `input.image[0]` 是相对媒体根目录 `T1_MEDIA_ROOT` 的 POSIX 相对路径（例：`CAMUS/images/patient0001/patient0001_2CH_half_sequence/00003.png`），**不含任何机器绝对路径**。
- 路径解析：`ABS_PATH = Path(config["profiles"][active_profile]["T1_MEDIA_ROOT"]) / sample["input"]["image"][0]`。
- 配置文件：`D:/超声数据集/CUU-Bench-Tasks/configs/data_roots.yaml`（`windows` profile 已配置 `T1_MEDIA_ROOT`；`linux` 为待配置占位符，迁移服务器时只改配置，不改 JSONL）。
- 当前 Windows profile 的 `T1_MEDIA_ROOT` 指向 `CUU-Bench-Tasks/derived_media/T1_VIEW_CLASSIFICATION/`，其下布局：

```text
T1_VIEW_CLASSIFICATION(媒体根)/
├── EV9V/images/<video_name>/<frame:05d>.jpg                              # 原始 JPEG 字节复制
├── CAMUS/images/<patient>/<patient>_<view>_half_sequence/<frame:05d>.png # NIfTI half_sequence 序列抽帧转 PNG
├── SegRWMA/images/<patient>-2D-<view>/<frame:05d>.png                    # NIfTI 2D序列抽帧转 PNG
├── EchoNet-Dynamic/images/<FileName>/<frame:05d>.png                     # AVI MJPEG 抽帧转 PNG (112×112)
└── EchoNet-LVH/images/<HashedFileName>/<frame:05d>.png                   # AVI MJPEG 抽帧转 PNG (原始分辨率)
```

## 3. 任务与样本格式（JSONL，UTF-8，每行一条）

固定问题文本（所有样本完全一致）：

```text
{question}
```

每条样本字段：

| 字段 | 类型 | 说明 |
|---|---|---|
| `sample_id` | string | 全局唯一稳定 ID：`T1_<source>_<video/series/file>_f<frame:05d>`；CAMUS 为 `T1_CAMUS_<patient>_<view>_f<frame:05d>`（`<view>` ∈ 2CH/4CH） |
| `task_id` | string | 固定 `"VIEW_CLASSIFICATION"` |
| `source_dataset` | string | `EV9V` / `CAMUS` / `SegRWMA` / `EchoNet-Dynamic` / `EchoNet-LVH` |
| `input.image` | array[string] | 长度恰为 1，图像相对 `T1_MEDIA_ROOT` 的路径 |
| `question` | string | 固定问题文本（见上） |
| `options` | object | 键 A–J 各一次；值为 `中文切面名称（CLASS_CODE）`，10 个统一类别各出现一次 |
| `option_order` | array[string] | 固定 `["A",...,"J"]`，显式记录展示顺序；不依赖 JSON 键顺序 |
| `target.answer` | string | 模型监督目标：该样本正确选项字母 A–J |
| `target.class_code` | string | 唯一权威医学真值（10 类代码之一）；`options[target.answer]` 解析出的代码必须等于它 |
| `split` | string | `train` / `val` / `test` |
| `raw_view_label` | string | 原始标签：EV9V 原始代码（PLHLA/…）；CAMUS 2CH/4CH；SegRWMA A2C/A3C/A4C；EchoNet 为数据集定义标记 `A4C_CINE` / `PLAX_CINE` |
| `unified_view_code` | string | 同 `target.class_code`（统一类别代码，便于溯源） |
| `mapping_version` | string | 标签映射版本 `{mapping_version}` |
| `provenance` | object | 原始媒体引用 `original_media`（如 `N02_EV9V:Images.tar::Images/<video>/<frame>.jpg`、`K01_CAMUS:database_nifti/<patient>/<patient>_<view>_half_sequence.nii.gz`）、`video_id`/`series_id`/`patient_id`、`frame_index`（0-based）、`n_frames`、`timestamp_sec`（不可靠或不需要时为 null）、`sampling_rule`、`width`/`height`（派生图尺寸；CAMUS/SegRWMA/EchoNet 含） |

**选项随机化**：每条样本以 `seed={option_seed}` 与 `sample_id` 的 SHA-256 派生独立确定性随机数，将 10 个类别随机排列映射到 A–J；训练/验证/测试同样随机化；同一 `sample_id` 重复构建结果完全一致。**作答时只输出 A–J 单个字母，不输出类别代码或解释。**

## 4. 最终真实统计

- **总样本**：{total_samples} 条（train {n_train} / val {n_val} / test {n_test}）
- **实际类别数**：{n_classes_present} / 10（{class_presence_note}）

### 4.1 各 split × 类别分布

{class_split_table}

### 4.2 各 split × 来源分布

{source_split_table}

### 4.3 类别 × 来源（全体）

{class_source_table}

### 4.4 答案字母分布（各 split）

{letter_table}

完整 类别×字母 交叉表见 `metadata/dataset_info.json → counts.by_split.<split>.class_x_answer_letter`。

### 4.5 各来源原始派生分辨率分布（本数据集不缩放）

{resolution_table}

> 注：分辨率是各来源采集/发布时的原始形态，差异较大且与来源强相关；本数据集**不做统一缩放**，统一尺寸处理由下游 DataLoader / 模型图像处理器完成（见 §10）。完整分布见 `metadata/dataset_info.json → counts.resolution_by_source`。

## 5. 标签体系与原始映射

10 个统一类别代码（严格固定，不增不减）：

| 代码 | 中文名 | 英文名 |
|---|---|---|
{label_table}

原始标签映射（详见 `metadata/label_schema.json → raw_to_unified_mapping`）：

{mapping_table}

- **明确排除 `PSAX_GENERAL`**。T1 的三个 PSAX 层面类别采用 **EV9V 的细分 PSAX 标签**：`PMVLSA→PSAX_MV`（二尖瓣水平）、`PPMLSA→PSAX_PM`（乳头肌水平）、`PMASA→PSAX_APICAL`（心尖水平）；EV9V 也是本数据集唯一提供 PSAX 细分层面的来源（其余四个来源不含 PSAX 样本）。EV9V 同时保留的 `PASA` 仅标为 Parasternal Short Axis View、未注明具体层面，无法确定属于哪一层面，不能猜测归入三个具体层面，也不另设 `PSAX_GENERAL`，因此**排除 EV9V 的 PASA 切面**（269 视频 / 37,248 帧），不进入任何具体 PSAX 类别。这不是因为 EV9V 划分粗，而是 EV9V 在三层面细分之外另有一个未分层的泛化类。
- `PMPALA` 英文全称 **Pulmonary Main Pulmonary Artery Long Axis View** 已按 EV9V 原始数据卡 `raw/README.md §Dataset Structure` 9 类表原文核实（英文与中文“肺动脉主干长轴切面”一致）；统一代码仍沿用 EV9V 原始代码 `PMPALA`。

## 6. 划分协议与可复现性

| 来源 | 划分依据 | 粒度 | 备注 |
|---|---|---|---|
| EV9V | 官方 `raw/{{train,validation,test}}_labeled.txt` | 视频（README 称患者级 504/72/127 患者） | `validation`→`val`；本地无患者键，无法独立复核患者级隔离；检查会话时间戳代理跨 split = 0 |
| CAMUS | 官方 `database_split/subgroup_*.txt` | 患者（400/50/50） | 本地已逐患者核对 |
| SegRWMA | **自建**（无官方划分）患者级 70/15/15，`seed={segrwma_seed}` | 患者（最终 {segrwma_final_patients} 人） | 自建划分，非官方；同一患者所有序列/帧同一 split；最终患者数含空白帧/重复剔除后结果 |
| EchoNet-Dynamic | 官方 `FileList.Split`（TRAIN/VAL/TEST→train/val/test） | 视频（7,465/1,288/1,277） | 本地无患者键；官方视频级划分 |
| EchoNet-LVH | 官方 `MeasurementsList.split`（逐视频一致） | 视频（10,490/1,167/343） | 本地无患者键；官方视频级划分 |

**抽帧规则**： cine/序列类来源（EV9V、CAMUS、SegRWMA、EchoNet-Dynamic、EchoNet-LVH）统一 `uniform_center_k3`：
`idx_j = floor((j+0.5)*N/3), j=0,1,2`（0-based，N<3 时取全部帧，不复制）；同一 cine/序列/患者派生帧继承同一 split。
CAMUS 从每位患者 2CH/4CH 各一条 `*_half_sequence.nii.gz` 多帧序列（T=10–42）中抽取 3 帧，共 500 患者 × 2 视图 × 3 帧 = 3,000 条；不再单独纳入 ED/ES 静态帧（ED/ES 单帧本为 half_sequence 的首/尾帧，若同时纳入会造成重复）。具体序列 ID、帧索引与原始媒体路径均保留在每条样本 `provenance` 中。

**构建命令**（Python 3，依赖 numpy / Pillow / nibabel / PyAV / PyYAML）：

```bash
cd D:/超声数据集/CUU-Bench-Tasks
python scripts/t1_view_classification/build_t1.py --step extract --sources EV9V,CAMUS,SegRWMA,EchoNet-Dynamic,EchoNet-LVH --workers 4
python scripts/t1_view_classification/build_t1.py --step assemble
```

- 代码版本：`{code_version}`；`build_t1.py` SHA-256：`{code_sha256}`；选项随机种子 `{option_seed}`；SegRWMA 自建划分种子 `{segrwma_seed}`。
- 中间抽取审计缓存在 `scripts/t1_view_classification/_work/`（非交付目录），含逐源抽取审计 JSON；交付目录不保留 `annotations/audits/indexes/splits` 等中间目录。

## 7. 排除与隔离摘要（详见 `metadata/dataset_info.json → exclusions`）

{exclusions_summary}

## 8. 加载示例

```python
import json, yaml
from pathlib import Path
from PIL import Image

cfg = yaml.safe_load(open("D:/超声数据集/CUU-Bench-Tasks/configs/data_roots.yaml", encoding="utf-8"))
root = Path(cfg["profiles"][cfg["active_profile"]]["T1_MEDIA_ROOT"])

def load_split(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = json.loads(line)
            img = Image.open(root / s["input"]["image"][0]).convert("L")
            yield s, img

# 渲染 prompt（按 option_order 顺序）
def render_prompt(s):
    opts = "\\n".join(f"{{l}}. {{s['options'][l]}}" for l in s["option_order"])
    return f"{{s['question']}}\\n{{opts}}"

# 构造监督目标：target.answer 即正确字母；target.class_code 为权威类别
```

## 9. 评测协议（`scripts/t1_view_classification/evaluate_t1.py`）

1. 读取模型原始输出（JSONL：`{{"sample_id":..., "output":"..."}}`），校验是否为**单个合法 A–J 字母**；无效输出单独计数，不猜测纠正。
2. 按该样本 `options` 将字母映射回统一类别代码。
3. 与 `target.class_code` 比较，输出 Accuracy、Macro-F1、每类 Precision/Recall、混淆矩阵。
4. 按 `source_dataset` 分别报告，并报告各 split 的类别与答案位置分布。
5. 测试集不得用于训练、badcase mining、阈值调优或选项随机化策略选择；正式评测前冻结 `data/test.jsonl`、`label_schema.json` 与评测脚本。

## 10. 下游统一尺寸处理与对照实验原则（已确认）

本数据集**保留原始派生分辨率，不做统一缩放、拉伸或裁剪**，只记录每张图的真实尺寸。后续训练与评测必须遵循以下原则：

1. **原始图像保持不变**：不覆盖、不重编码 `derived_media/T1_VIEW_CLASSIFICATION/` 下的图像；任何尺寸变换都在读取后在线完成。
2. **T1 的统一尺寸处理放在 DataLoader / 模型图像处理器中**：数据集层不承担 resize。
3. **优先采用等比例缩放 + Padding**，而不是直接拉伸或中心裁剪：以保持心尖扇形/扇形声窗的几何比例和完整视野，避免裁掉心尖、房室瓣或侧壁等判别区域（CAMUS 等来源宽高比并非标准 4:3，直接拉伸会引入额外几何形变）。
4. **224、336、448 作为验证集对照实验的候选尺寸**：在验证集（val）上系统对比这三个输入尺寸，不改动 test；最终评测只跑预先选定的配置。
5. **最终选择需要结合 Qwen3-VL 的视觉处理机制和精细切面分类结果**：需要计算 Qwen3-VL 的 patch/视觉 token 网格与目标分辨率的对应关系（例如 resize 后 token 数、是否触发动态分辨率/分块、`resize + pad` 后有效前景占比），并以 10 类精细切面的验证集 Macro-F1、逐类 Recall（尤其 A3C/A5C/SC4C/PSAX_PM 等稀有类）和混淆矩阵作为选择依据，而不是只看总体 Accuracy 或单一尺寸惯例。
6. **保留来源分组评估**：统一分辨率只改变输入尺度，不能把不同来源的域差异（设备、增益、UI、扇形边界、声学纹理、标签先验）等同为消除；所有主结果与消融必须继续按 `source_dataset` 分层报告 Accuracy / Macro-F1 / 逐类指标，跨来源混合 Macro-F1 必须与来源分组指标同时呈现。

> 说明：以上是下游实验协议，不改变本数据集的 JSONL 或图像内容；本数据集的 `metadata/dataset_info.json → downstream_preprocessing_protocol` 同步记录同一组原则。

## 11. 许可、引用与限制

### 许可摘要

| 来源 | 本地版本 / 数据卡 | 许可 | 使用约束 |
|---|---|---|---|
| EV9V | `N02_EV9V/raw/README.md`（CC BY 4.0；5,138 视频 / 910,579 帧 / 9 类） | CC BY 4.0 | 署名；仅研究用途，非临床诊断 |
| CAMUS | `CAMUS_public/README.md` + `database_split/LICENSE_TERMS.md` | CC BY-NC-SA 4.0 | 非商业研究；必须引用 Leclerc et al., IEEE TMI 2019；需接受 CREATIS 条款 |
| SegRWMA | `N03_SegRWMA/extracted/.../wallMotion`（本地 198 患者；2D 529 序列） | CC BY-NC 4.0（Kaggle 条款） | 非商业研究；署名 |
| EchoNet-Dynamic | zip 内 `FileList.csv`；官方页 echonet.github.io/dynamic（2026-12-27 核对） | Stanford EchoNet-Dynamic Research Use Agreement | 研究用途；不得再分发 |
| EchoNet-LVH | zip 内 `MeasurementsList.csv`；官方页 echonet.github.io/lvh（2026-12-27 核对） | Stanford EchoNet-LVH Research Use Agreement | 研究用途；不得再分发 |

### 限制（必须随数据阅读）

1. **EchoNet-Dynamic / EchoNet-LVH 切面为数据集级定义证据**（全库单一 A4C / PLAX cine），无逐样本人工切面标注列；帧级标签继承自 cine 级定义，不等同于逐帧人工复核。需要人工抽检时可查阅 `metadata/dataset_info.json → quality_audit` 与构建脚本记录。
2. **患者级隔离**：仅 CAMUS 可依据患者 ID 验证患者级划分；SegRWMA 自建患者级划分；EV9V 本地无患者键（官方称患者级 504/72/127，无法独立复核）；EchoNet-Dynamic/LVH 无患者键（官方视频级划分）。跨来源患者重叠无法用本地 ID 核验，**未知**，不得宣称已跨库患者级去重。
3. **类别不均衡**：EchoNet 两个来源贡献大量 A4C/PLAX，稀有类（A3C、A5C、SC4C、PSAX_PM 等）主要/仅由 EV9V 或 SegRWMA 提供；未通过复制或重采样凑均衡。
4. **格式/域差异**：分辨率 112×112 ～ 1181×973（CAMUS 内部 74 种、EchoNet-LVH 8 种、SegRWMA 2 种、EV9V 固定 320×240、EchoNet-Dynamic 固定 112×112），本数据集保留原始派生尺寸不做缩放；来源方向已修正为直立扇形显示（CAMUS transpose；SegRWMA rot90(T,2)），但设备 UI、增益、声窗与扇形边界差异保留，属真实域差异；下游按 §10 等比例缩放+padding 并在来源分组下报告结果。
5. **EchoVQA 未纳入**：混合 view+quality 标签、无 LICENSE、own 上游与患者键不明、QA 由 GPT-4o 生成，不能作为切面金标准（隔离，不计入）。
6. **`PMPALA` 命名依据**：英文全称 **Pulmonary Main Pulmonary Artery Long Axis View** 已由 EV9V 原始数据卡 `raw/README.md §Dataset Structure` 9 类表核实，`name_en` 已填入（同时保留证据字段 `name_en_evidence`）；统一类别代码仍沿用 EV9V 原始代码 `PMPALA`。
7. **SegRWMA 上游内容缺陷**：抽样帧中检出 42 张全黑/常数空白帧（跨患者/跨视图同哈希）；`patient26↔27`（A3C/A4C）与 `patient102↔103`（A4C）整段序列抽帧字节完全相同（疑似重复患者记录）。已排除空白帧并按内容哈希保留唯一副本（优先 test/val，其次 train sample_id 最小），但无法排除未被抽中的帧中的其他上游重复或患者 ID 错标。
8. **CAMUS 采样口径（v1.1.0 更新）**：CAMUS 原先仅纳入 ED/ES 静态单帧（2,000 条），v1.1.0 起改为从每患者 2CH/4CH 的 `*_half_sequence.nii.gz` 多帧序列按 `uniform_center_k3` 抽 3 帧（共 3,000 条），与其他 cine 来源一致；ED/ES 静态帧不单独纳入（为 half_sequence 首/尾帧，避免重复）。新 CAMUS 抽帧未检出空白帧或内容哈希重复；原始静态帧上游 `patient0033_4CH_ED`↔`patient0068_4CH_ED` 同哈希问题不再影响本轮抽帧结果。新 CAMUS 抽帧与全库其他来源哈希交叉核对无重复。

### 引用

- EV9V: Gou B, et al. Spatio-Temporal Fusion Model for Standard View Classification of Echocardiographic Videos. arXiv:2606.17437 (2026). Hugging Face `bgx666/EV9V`.
- CAMUS: Leclerc S, et al. Deep Learning for Segmentation using an Open Large-Scale Dataset in 2D Echocardiography. IEEE TMI 2019;38(9):2198-2210. doi:10.1109/TMI.2019.2900516.
- SegRWMA: Xiaowei Xu, et al. Segment-level Assessment of Regional Wall Motion Abnormality from Echocardiography Images (GitHub). 
- EchoNet-Dynamic: Ouyang D, et al. video-based deep learning algorithm for echocardiographic assessment of cardiac function. Nature 2020.
- EchoNet-LVH: Duffy G, et al. JAMA Cardiology 2022.
- TTE 切面命名参考：Mitchell C, et al. ASE Guidelines, JASE 2019.
"""


def build_readme(dataset_info, label_schema):
    c = dataset_info["counts"]
    classes = B.CLASS_CODES
    # 4.1 class split table
    lines = ["| 类别 | " + " | ".join(B.SPLITS) + " | 合计 |", "|---|---:|---:|---:|---:|"]
    for code in classes:
        row = [dataset_info["counts"]["by_split"][sp]["by_class"].get(code, 0) for sp in B.SPLITS]
        lines.append(f"| `{code}` | " + " | ".join(str(x) for x in row) + f" | {sum(row)} |")
    tot = [dataset_info["counts"]["by_split"][sp]["n_samples"] for sp in B.SPLITS]
    lines.append("| **合计** | " + " | ".join(str(x) for x in tot) + f" | {sum(tot)} |")
    class_split_table = "\n".join(lines)

    # 4.2 source split table
    lines = ["| 来源 | " + " | ".join(B.SPLITS) + " | 合计 |", "|---|---:|---:|---:|---:|"]
    for src in B.ALL_SOURCES:
        row = [dataset_info["counts"]["by_split"][sp]["by_source"].get(src, 0) for sp in B.SPLITS]
        if sum(row) == 0:
            continue
        lines.append(f"| {src} | " + " | ".join(str(x) for x in row) + f" | {sum(row)} |")
    lines.append("| **合计** | " + " | ".join(str(x) for x in tot) + f" | {sum(tot)} |")
    source_split_table = "\n".join(lines)

    # 4.3 class source table
    lines = ["| 类别 | " + " | ".join(B.ALL_SOURCES) + " | 合计 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for code in classes:
        row = [dataset_info["counts"]["by_class_source"].get(code, {}).get(src, 0) for src in B.ALL_SOURCES]
        lines.append(f"| `{code}` | " + " | ".join(str(x) for x in row) + f" | {sum(row)} |")
    class_source_table = "\n".join(lines)

    # 4.4 letters
    lines = ["| split | " + " | ".join(B.LETTERS) + " |", "|---|" + "---:|" * 10]
    for sp in B.SPLITS:
        row = dataset_info["counts"]["by_split"][sp]["by_answer_letter"]
        lines.append(f"| {sp} | " + " | ".join(str(row[l]) for l in B.LETTERS) + " |")
    letter_table = "\n".join(lines)

    # 4.5 resolution distribution by source (top 8; full in metadata)
    lines = ["| 来源 | 样本数 | 不同分辨率数 | 主要分辨率（样本数；最多列前 8 项） |", "|---|---:|---:|---|"]
    for src in B.ALL_SOURCES:
        r = dataset_info["counts"].get("resolution_by_source", {}).get(src)
        if not r:
            continue
        top = "；".join(f"{k} × {v}" for k, v in list(r["counts"].items())[:8])
        if len(r["counts"]) > 8:
            top += f"；…（其余 {len(r['counts']) - 8} 种见 metadata）"
        lines.append(f"| {src} | {r['total']} | {r['n_distinct']} | {top} |")
    resolution_table = "\n".join(lines)

    # label table（表头已在模板中）
    lines = []
    for cl in label_schema["classes"]:
        en = cl["name_en"] or "—"
        lines.append(f"| `{cl['code']}` | {cl['name_zh']} | {en} |")
    label_table = "\n".join(lines)

    # mapping table
    lines = ["| 来源 | 原始标签 | 统一类别 | 状态 | 说明 |", "|---|---|---|---|---|"]
    for m in label_schema["raw_to_unified_mapping"]:
        lines.append(f"| {m['source_dataset']} | `{m['raw_label']}` | {('`'+m['unified_code']+'`') if m.get('unified_code') else '—'} | {m['status']} | {m.get('note', m.get('reason_code',''))} |")
    mapping_table = "\n".join(lines)

    present_classes = [c for c in classes if c["by_class"] > 0] if False else [c for c in classes if c in dataset_info["counts"]["by_class"] and dataset_info["counts"]["by_class"][c] > 0]
    presence_note = "全部 10 类均有正式样本" if len(present_classes) == 10 else f"缺失类别: {[c for c in classes if c not in present_classes]}"

    ex = dataset_info["exclusions"]
    ex_lines = []
    for e in ex.get("summary", []):
        ex_lines.append(f"- **{e['source_dataset']}** · `{e.get('reason_code','')}`：{e['count_desc']} — {e.get('description','')}")
    exclusions_summary = "\n".join(ex_lines) if ex_lines else "（无）"

    di = dataset_info
    ts = di["build_timestamp"]
    return README_TEMPLATE.format(
        code_version=di["code_commit_or_version"],
        build_ts=ts,
        mapping_version=di["mapping_version"],
        class_set_version=di["class_set_version"],
        segrwma_final_patients=di["split_protocol"]["SegRWMA"]["patient_counts_final"]["total"],
        question=B.QUESTION_TEXT,
        option_seed=di["option_randomization"]["seed"],
        segrwma_seed=di["split_protocol"]["SegRWMA"]["seed"],
        total_samples=di["counts"]["total_samples"],
        n_train=di["counts"]["by_split"]["train"]["n_samples"],
        n_val=di["counts"]["by_split"]["val"]["n_samples"],
        n_test=di["counts"]["by_split"]["test"]["n_samples"],
        n_classes_present=len(present_classes),
        class_presence_note=presence_note,
        class_split_table=class_split_table,
        source_split_table=source_split_table,
        class_source_table=class_source_table,
        letter_table=letter_table,
        resolution_table=resolution_table,
        label_table=label_table,
        mapping_table=mapping_table,
        exclusions_summary=exclusions_summary,
        code_sha256=di["code_sha256"],
    )


# ---------------------------------------------------------------------------
# 组装主流程
# ---------------------------------------------------------------------------
def assemble():
    t0 = time.time()
    prof, public, media, srcs = B.paths()
    media.mkdir(parents=True, exist_ok=True)
    audits = {}
    for s in B.ALL_SOURCES:
        p = B.audit_path(s)
        if not p.exists():
            raise RuntimeError(f"missing audit for {s}: {p}")
        audits[s] = _read_json(p)
    records = B.load_all_records()
    expected = {s: audits[s]["extracted_samples"] for s in B.ALL_SOURCES}
    rec_counts = collections.Counter(r["source_dataset"] for r in records)
    print("records:", dict(rec_counts), "expected:", expected, flush=True)
    for s in B.ALL_SOURCES:
        if rec_counts.get(s, 0) != expected[s]:
            raise RuntimeError(f"record count mismatch for {s}: {rec_counts.get(s,0)} vs {expected[s]}")

    # 生成候选样本（原始抽取产物，确定性顺序：按 source 固定顺序 -> sample_id 排序）
    candidates = []
    for s in B.ALL_SOURCES:
        rs = sorted([r for r in records if r["source_dataset"] == s], key=lambda x: x["sample_id"])
        candidates.extend(B.make_sample(r) for r in rs)
    ids = [s["sample_id"] for s in candidates]
    if len(ids) != len(set(ids)):
        raise RuntimeError("duplicate sample_id in generated samples")

    # 逐图可读性/像素统计/哈希（带磁盘缓存，重跑秒级复用）
    img_info = inspect_images(candidates, media)

    # ---- QA 过滤 1：空白/常数帧（无解剖信息，标签不可靠）----
    blank_excluded = []
    nonblank = []
    for s in candidates:
        rel = s["input"]["image"][0]
        c = img_info.get(rel)
        if c and c.get("qc_status") == "OK" and c.get("is_blank"):
            blank_excluded.append({
                "sample_id": s["sample_id"], "source_dataset": s["source_dataset"], "split": s["split"],
                "raw_view_label": s["raw_view_label"], "unified_view_code": s["unified_view_code"],
                "media_relpath": rel, "min": c.get("min"), "max": c.get("max"), "std": c.get("std"),
                "reason_code": "blank_or_near_constant_frame",
            })
        else:
            nonblank.append(s)

    # ---- QA 过滤 2：内容哈希完全重复（保留一条；test>val>train，其次 sample_id 最小）----
    split_priority = {"test": 0, "val": 1, "train": 2}
    by_hash = collections.defaultdict(list)
    for s in nonblank:
        c = img_info.get(s["input"]["image"][0])
        if c and c.get("qc_status") == "OK":
            by_hash[c["sha256"]].append(s)
    samples = []
    dedupe_excluded = []
    pre_dedupe_groups = []
    for h, group in by_hash.items():
        if len(group) == 1:
            samples.append(group[0])
            continue
        gs = sorted(group, key=lambda x: (split_priority.get(x["split"], 9), x["sample_id"]))
        keep = gs[0]
        samples.append(keep)
        pre_dedupe_groups.append({
            "hash_prefix": h[:16],
            "group_size": len(group),
            "splits_before": sorted({x["split"] for x in group}),
            "sources": sorted({x["source_dataset"] for x in group}),
            "classes_before": sorted({x["unified_view_code"] for x in group}),
            "kept_sample_id": keep["sample_id"],
            "kept_split": keep["split"],
            "dropped": [
                {"sample_id": x["sample_id"], "split": x["split"], "source_dataset": x["source_dataset"],
                 "raw_view_label": x["raw_view_label"], "unified_view_code": x["unified_view_code"]}
                for x in gs[1:]
            ],
        })
        for x in gs[1:]:
            dedupe_excluded.append({
                "sample_id": x["sample_id"], "source_dataset": x["source_dataset"], "split": x["split"],
                "raw_view_label": x["raw_view_label"], "unified_view_code": x["unified_view_code"],
                "media_relpath": x["input"]["image"][0], "kept_sample_id": keep["sample_id"],
                "reason_code": "exact_duplicate_content_hash",
            })
    src_order = {s: i for i, s in enumerate(B.ALL_SOURCES)}
    samples.sort(key=lambda s: (src_order[s["source_dataset"]], s["sample_id"]))
    # 空白帧按来源、去重按来源统计
    blank_by_source = dict(collections.Counter(x["source_dataset"] for x in blank_excluded))
    dedupe_by_source = dict(collections.Counter(x["source_dataset"] for x in dedupe_excluded))
    print(f"QA filters: candidates={len(candidates)} blank_excluded={len(blank_excluded)} by_source={blank_by_source} "
          f"dedupe_excluded={len(dedupe_excluded)} by_source={dedupe_by_source} final={len(samples)}", flush=True)

    # 硬性 QC（最终样本集）
    expected_final = {s: audits[s]["extracted_samples"] - blank_by_source.get(s, 0) - dedupe_by_source.get(s, 0) for s in B.ALL_SOURCES}
    checks, errors, hashes = run_hard_checks(samples, media, expected_final, img_info)
    print("QC checks:", json.dumps(checks, ensure_ascii=False)[:1500], flush=True)

    # 写出 JSONL（无论 QC WARN 均写出以便审阅；FAIL 则标记在 metadata 中）
    if DATA_DIR.exists():
        shutil.rmtree(DATA_DIR)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for sp in B.SPLITS:
        ss = sorted([s for s in samples if s["split"] == sp], key=lambda x: x["sample_id"])
        with open(DATA_DIR / f"{sp}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for s in ss:
                f.write(json.dumps(s, ensure_ascii=False, separators=(",", ":")) + "\n")

    # 统计
    by_split = {sp: _summarize_subset([s for s in samples if s["split"] == sp]) for sp in B.SPLITS}
    overall = _summarize_subset(samples)
    by_class = overall["by_class"]
    by_class_source = {src: dict(v) for src, v in overall["by_source_class"].items()}
    # 组织成 class -> source
    class_by_source = {c: {src: overall["by_source_class"].get(src, {}).get(c, 0) for src in B.ALL_SOURCES if src in overall["by_source_class"]} for c in B.CLASS_CODES}
    # 各来源原始派生分辨率分布（来自逐图像 QC/像素尺寸，不缩放）
    resolution_by_source = {}
    for src in B.ALL_SOURCES:
        cnt = collections.Counter()
        for s in samples:
            if s["source_dataset"] != src:
                continue
            c = img_info.get(s["input"]["image"][0], {})
            if c.get("qc_status") == "OK":
                cnt[f"{c['width']}x{c['height']}"] += 1
        resolution_by_source[src] = {
            "total": sum(cnt.values()),
            "n_distinct": len(cnt),
            "counts": dict(cnt.most_common()),
        }
    counts = {
        "total_samples": len(samples),
        "n_classes_present": sum(1 for c in B.CLASS_CODES if by_class[c] > 0),
        "classes_present": [c for c in B.CLASS_CODES if by_class[c] > 0],
        "classes_absent": [c for c in B.CLASS_CODES if by_class[c] == 0],
        "resolution_by_source": resolution_by_source,
        "by_split": by_split,
        "by_class": by_class,
        "by_source": overall["by_source"],
        "by_class_source": class_by_source,
        "by_source_class": by_class_source,
        "by_answer_letter": overall["by_answer_letter"],
        "class_x_answer_letter": overall["class_x_answer_letter"],
        "groups": {
            "overall": _group_stats(samples),
            "by_split": {sp: _group_stats([s for s in samples if s["split"] == sp]) for sp in B.SPLITS},
        },
    }

    # 排除与隔离摘要
    excluded = B.audit_excluded_sources()
    ev = audits["EV9V"]
    seg = audits["SegRWMA"]
    summary = [
        {
            "source_dataset": "EV9V",
            "reason_code": "psax_general_label_level_unspecified_in_ev9v_fine_taxonomy",
            "count_desc": f"{ev['excluded_videos_by_raw_label'].get('PASA',0)} 个视频 / {ev['excluded_videos_by_raw_label_frames'].get('PASA',0)} 帧（EV9V 原始 PASA 类）",
            "description": "EV9V 的 PSAX 划分较细：PMVLSA/PPMLSA/PMASA 分别对应二尖瓣/乳头肌/心尖水平，T1 的三个 PSAX 层面类别（PSAX_MV/PSAX_PM/PSAX_APICAL）即采用 EV9V 这套细分标签，EV9V 也是本数据集唯一提供 PSAX 细分层面的来源（其余四个来源不含 PSAX 样本）。EV9V 同时保留的 PASA 仅标为 Parasternal Short Axis View、未注明具体层面，无法确定属于哪一层，不能猜测归入任一层，也不另设 PSAX_GENERAL（闭集 10 类硬约束），因此排除 EV9V 的 PASA 切面，整视频排除、不进入任何具体 PSAX 类别。",
            "status": "已核实但排除",
        },
        {
            "source_dataset": "SegRWMA",
            "reason_code": "not_2d_bmode_subset",
            "count_desc": f"LVO {seg['wallmotion_modality_image_counts'].get('LVO',0)} 序列 + MCE {seg['wallmotion_modality_image_counts'].get('MCE',0)} 序列（未纳入本轮 T1）",
            "description": "实施说明 §3.1 限定 SegRWMA 仅使用 2D B-mode 子集并核验后使用；LVO（左室造影）与 MCE（心肌声学造影）非 2D B-mode，不纳入；另有 6 个非 2D 异常命名文件不涉及 2D 子集。",
            "status": "已核实但排除",
        },
        {
            "source_dataset": "EchoVQA",
            "reason_code": "mixed_labels_license_unclear_upstream_unclear",
            "count_desc": f"{excluded['EchoVQA']['category_mapping_entries']} 条映射（本地 own 图像 {excluded['EchoVQA']['local_images']} 张；withheld {sum(excluded['EchoVQA']['withheld_category_counts'].values())} 条）",
            "description": "category 为切面+质量+结构可见性混合类（非 T1 10 类纯切面标签）；目录无 LICENSE；own 帧上游/授权链与患者键不明；VQA 对话由 GPT-4o 生成不得反推切面；官方 split 粒度不可核。全部隔离待核验，不进入正式 split。",
            "status": "待核验/隔离",
            "detail": excluded["EchoVQA"],
        },
        {
            "source_dataset": "被排除的非 T1 来源（本地其他阶段数据集）",
            "reason_code": "no_gold_view_labels_or_weak_only",
            "count_desc": "CardiacNet / EchoXFlow / RHD 等未纳入",
            "description": "不在实施说明 §3.1 T1 首轮优先审计清单：CardiacNet 无逐样本切面标签（仅疾病分组与四腔分割待核）；EchoXFlow view_classifier_probabilities 为自动分类器预测（弱标签，不得充当金标准）；RHD 无逐样本切面标签且仅部分下载。均不进入 T1。",
            "status": "未纳入（已有本地清点证据）",
        },
        {
            "source_dataset": "构建期内容 QC（多来源）",
            "reason_code": "blank_frame_and_exact_duplicate",
            "count_desc": f"空白/常数帧 {len(blank_excluded)} 条（{blank_by_source}）；内容哈希完全重复去除 {len(dedupe_excluded)} 条（{dedupe_by_source}）",
            "description": "逐图灰度统计检出全黑/常数帧（max-min<=2 或 std<1 或 max<5），无解剖信息且跨患者/跨视图标签冲突 → 排除；SHA-256 完全相同的重复图像（含 SegRWMA 跨患者/跨切面同名序列上游重复）按 test>val>train、sample_id 最小保留 1 条，其余排除并记录 kept_sample_id。v1.1.0 起 CAMUS 从 half_sequence 重新抽帧（3,000 条），复核无空白帧、无内容哈希重复。",
            "status": "已核实并排除",
        },
    ]
    exclusions = {
        "total_excluded_or_isolated": {
            "EV9V_PASA_videos": ev["excluded_videos_by_raw_label"].get("PASA", 0),
            "EV9V_PASA_frames": ev["excluded_videos_by_raw_label_frames"].get("PASA", 0),
            "SegRWMA_non_2D_series": {k: v for k, v in seg["wallmotion_modality_image_counts"].items() if k != "2D"},
            "EchoVQA_mapping_entries_isolated": excluded["EchoVQA"]["category_mapping_entries"],
            "EchoVQA_local_own_images_isolated": excluded["EchoVQA"]["local_images"],
            "build_time_blank_frames_removed": len(blank_excluded),
            "build_time_blank_frames_removed_by_source": blank_by_source,
            "build_time_exact_duplicates_removed": len(dedupe_excluded),
            "build_time_exact_duplicates_removed_by_source": dedupe_by_source,
            "corrupted_or_unreadable_media": sum(1 for c in checks if c["check"] == "image_paths_exist_readable_nonempty" and c["status"] != "PASS"),
            "decode_failures": {
                "EV9V_bad_jpeg_members": ev.get("bad_jpeg_members", 0),
                "CAMUS": len(audits["CAMUS"].get("failures", [])),
                "SegRWMA": len(seg.get("sequences_failed", [])),
                "EchoNet-Dynamic": len(audits["EchoNet-Dynamic"].get("failures", [])),
                "EchoNet-LVH": len(audits["EchoNet-LVH"].get("failures", [])),
            },
        },
        "build_time_content_qc": {
            "method": "per-image grayscale stats (min,max,std) + SHA-256 over file bytes; computed by scripts/t1_view_classification/build_t1_assemble.py::inspect_images",
            "blank_rule": "mx - mn <= 2 OR std < 1.0 OR max < 5 (uint8 grayscale)",
            "blank_frames_removed": blank_excluded,
            "duplicate_rule": "exact SHA-256 equal: keep one per hash, priority test > val > train, then lexicographically smallest sample_id",
            "duplicate_groups_before_dedupe": pre_dedupe_groups,
            "duplicates_removed": dedupe_excluded,
            "note": "去重仅依据派生的抽帧/导出单图字节哈希；同一 cine 未抽中的帧或不同缩放/压缩无法被此审计覆盖。",
        },
        "summary": summary,
        "excluded_sources_audit": excluded,
    }

    # 患者/视频级隔离 & 重叠审计
    def _cross_split_for(source, keyfunc):
        g = collections.defaultdict(set)
        for s in samples:
            if s["source_dataset"] == source:
                g[keyfunc(s)].add(s["split"])
        return sum(1 for v in g.values() if len(v) > 1), len(g)
    ev_recs = [s for s in samples if s["source_dataset"] == "EV9V"]
    ev_sess = collections.defaultdict(set)
    for s in ev_recs:
        vid = s["provenance"]["video_id"]
        ev_sess["_".join(vid.split("_")[:3])].add(s["split"])
    ev_video_leak, ev_video_n = _cross_split_for("EV9V", lambda s: s["provenance"]["video_id"])
    ev_sess_leak = sum(1 for v in ev_sess.values() if len(v) > 1)
    cam_p_leak, cam_p_n = _cross_split_for("CAMUS", lambda s: s["provenance"]["patient_id"])
    seg_p_leak, seg_p_n = _cross_split_for("SegRWMA", lambda s: s["provenance"]["patient_id"])
    dyn_v_leak, dyn_v_n = _cross_split_for("EchoNet-Dynamic", lambda s: s["provenance"]["video_id"])
    lvh_v_leak, lvh_v_n = _cross_split_for("EchoNet-LVH", lambda s: s["provenance"]["video_id"])
    # hash duplicate (dedupe 前审计 + 去重后确认)
    hg = collections.defaultdict(list)
    for s in samples:
        h = hashes.get(s["input"]["image"][0])
        if h:
            hg[h].append((s["split"], s["source_dataset"], s["sample_id"]))
    dup_after = {h: v for h, v in hg.items() if len(v) > 1}
    dup_summary = {
        "method": "SHA-256 over derived media file bytes (EV9V: original JPEG bytes; others: exported uint8 PNG)",
        "before_dedupe": {
            "total_extracted_samples": len(candidates),
            "unique_hashes": len({img_info[s['input']['image'][0]]['sha256'] for s in candidates if s['input']['image'][0] in img_info and img_info[s['input']['image'][0]].get('qc_status') == 'OK'}),
            "duplicate_hash_groups": len(pre_dedupe_groups),
            "groups_size_gt_2": sum(1 for g in pre_dedupe_groups if g["group_size"] > 2),
            "cross_split_duplicate_groups_before": sum(1 for g in pre_dedupe_groups if len(g["splits_before"]) > 1),
            "all_duplicate_groups_before": pre_dedupe_groups,
        },
        "removed_by_dedupe": len(dedupe_excluded),
        "removed_blank_frames": len(blank_excluded),
        "after_dedupe": {
            "final_samples": len(samples),
            "unique_hashes": len(hg),
            "duplicate_hash_groups_remaining": len(dup_after),
            "cross_split_duplicate_groups_remaining": sum(1 for v in dup_after.values() if len({x[0] for x in v}) > 1),
        },
        "note": "哈希相同只说明媒体文件字节重复，不等价于患者级去重；去重规则见 exclusions.build_time_content_qc。",
    }
    patient_overlap_audit = {
        "summary": "仅 CAMUS、SegRWMA 本地可恢复患者键并验证/构造患者级划分；EV9V 本地无患者键（官方称患者级，无法独立复核）；EchoNet-Dynamic/LVH 本地无患者键（官方视频级划分）。跨来源患者身份重叠无法判定，记为未知。",
        "per_source": {
            "EV9V": {
                "patient_id_recoverable": False,
                "split_granularity": "video；官方声称 patient-level (504/72/127 patients)",
                "video_cross_split_groups": ev_video_leak,
                "video_groups": ev_video_n,
                "exam_session_proxy_groups": len(ev_sess),
                "exam_session_proxy_cross_split": ev_sess_leak,
                "conclusion": "本地仅能验证官方 split 下视频不跨 split；以会话时间戳代理检查跨 split=0。无法独立复核患者级隔离，不宣称已完成患者级去重。",
            },
            "CAMUS": {
                "patient_id_recoverable": True,
                "split_granularity": "patient (official 400/50/50)",
                "patient_cross_split": cam_p_leak,
                "patients": cam_p_n,
                "conclusion": "官方患者级划分，患者跨 split=0（已验证）。",
            },
            "SegRWMA": {
                "patient_id_recoverable": True,
                "split_granularity": "patient (self-defined 70/15/15, seed 20261227; 非官方)",
                "patient_cross_split": seg_p_leak,
                "patients": seg_p_n,
                "conclusion": "自建患者级划分，患者跨 split=0（已验证）；同一患者所有序列/帧同一 split。",
            },
            "EchoNet-Dynamic": {
                "patient_id_recoverable": False,
                "split_granularity": "video (official TRAIN/VAL/TEST)",
                "video_cross_split": dyn_v_leak,
                "videos": dyn_v_n,
                "conclusion": "按官方视频级 split；无患者键，无法验证患者级隔离。",
            },
            "EchoNet-LVH": {
                "patient_id_recoverable": False,
                "split_granularity": "video (official train/val/test per video)",
                "video_cross_split": lvh_v_leak,
                "videos": lvh_v_n,
                "conclusion": "按官方视频级 split；无患者键，无法验证患者级隔离。",
            },
        },
        "cross_source_overlap": {
            "status": "unknown",
            "evidence": "各来源患者标识命名空间不同且 EV9V/EchoNet 无患者键；不同机构但无法排除同源/跨库患者重叠。",
            "known_source_clusters": "EchoNet-Dynamic 与 EchoNet-LVH 同属 Stanford EchoNet 体系，患者交叉未排除；CAMUS 与 EchoVQA-camus 派生同源（EchoVQA 已隔离）；SegRWMA 与 CardiacNet/EchoCP 同发布者簇（未纳入）。",
            "handling": "合并评测按来源分别报告（source-stratified）；不得将不同来源互称独立外部验证。",
        },
        "exact_duplicate_audit": dup_summary,
    }

    # 质量审计结论
    any_fail = any(c["status"] == "FAIL" for c in checks)
    acceptance = "PASS" if not any_fail else "FAIL"
    quality_audit = {
        "overall": acceptance,
        "checks": checks,
        "checks_passed": sum(1 for c in checks if c["status"] == "PASS"),
        "checks_failed": sum(1 for c in checks if c["status"] == "FAIL"),
        "checks_warn": sum(1 for c in checks if c["status"] == "WARN"),
        "manual_visual_verification": False,
        "manual_visual_note": "未做系统性人工逐图医学复核；构建过程仅对每源少量样本做目视抽检（方向、切面外观、空白帧确认），不构成医学质量终审；自动 QC 覆盖 schema、路径、可读性、尺寸、哈希与来源审计一致性。",
    }
    # SegRWMA 最终（QC 后）患者数按 split
    seg_pts_by_split = {sp: len({s["provenance"]["patient_id"] for s in samples if s["source_dataset"] == "SegRWMA" and s["split"] == sp}) for sp in B.SPLITS}
    seg_patient_counts_final = {**seg_pts_by_split, "total": len({s["provenance"]["patient_id"] for s in samples if s["source_dataset"] == "SegRWMA"})}

    build_ts = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec="seconds")
    code_sha = B.sha256_file(B.SCRIPT_PATH)

    dataset_info = {
        "task_id": B.TASK_ID,
        "task_name": "T1 Standard Echocardiographic View Classification",
        "specification_source": "心脏超声统一QA_VQA任务定义与标注规范_v0.4.7.md",
        "task_implementation_spec": "T1_标准切面识别数据集构建实施说明_v1.1.md",
        "specification_version": "0.4.7",
        "class_set_version": B.CLASS_SET_VERSION,
        "classes": B.CLASS_CODES,
        "question_template_version": B.QUESTION_TEMPLATE_VERSION,
        "question_text": B.QUESTION_TEXT,
        "mapping_version": B.MAPPING_VERSION,
        "option_randomization": {
            "seed": B.OPTION_SEED,
            "strategy": "per-sample deterministic: rng=random.Random(int.from_bytes(sha256(f'{seed}|{sample_id}').digest()[:8],'big')); perm=shuffled(canonical 10 classes); options[A-J]=中文名（代码）; target.answer=letter of target.class_code",
            "scope": "train / val / test 全部样本独立随机化",
        },
        "data_roots": {
            "T1_MEDIA_ROOT": {
                "config_key": "T1_MEDIA_ROOT",
                "config_file": "CUU-Bench-Tasks/configs/data_roots.yaml",
                "profile": prof.get("active_profile", None) or "windows",
                "path_relative_to_PUBLIC_DATA_ROOT": "CUU-Bench-Tasks/derived_media/T1_VIEW_CLASSIFICATION",
                "resolver": "profiles[active_profile].T1_MEDIA_ROOT in configs/data_roots.yaml",
                "note": "样本 input.image 相对该根目录解析；JSONL 内无本机绝对路径",
            },
            "RAW_SOURCE_ROOT_CONFIG_KEYS": {
                "PUBLIC_DATA_ROOT": "CUU-Bench",
                "paths": {
                    "EV9V": "PUBLIC_DATA_ROOT/Stage1_Foundation/N02_EV9V",
                    "CAMUS": "PUBLIC_DATA_ROOT/Stage1_Foundation/CAMUS_public",
                    "SegRWMA": "PUBLIC_DATA_ROOT/Stage1_Foundation/N03_SegRWMA/extracted",
                    "EchoNet-Dynamic": "PUBLIC_DATA_ROOT/Stage1_Foundation/K02_EchoNet-Dynamic/EchoNet-Dynamic.zip",
                    "EchoNet-LVH": "PUBLIC_DATA_ROOT/Stage1_Foundation/K03_EchoNet-LVH/EchoNet-LVH.zip",
                },
            },
        },
        "class_definitions": [
            {"code": c[0], "name_zh": c[1], "name_en": c[2], "definition": c[3]} for c in B.CLASSES
        ],
        "option_value_format": "中文切面名称（CLASS_CODE）",
        "question_text_exact_required": True,
        "sources": build_source_meta(audits, excluded, samples),
        "split_protocol": {
            "EV9V": {
                "basis": "official raw/{train_labeled,validation_labeled,test_labeled}.txt",
                "mapping": {"validation": "val"},
                "granularity": "video（官方 README 称按患者划分 504/72/127，本地无患者键无法复核）",
                "video_counts": audits["EV9V"]["raw_label_video_counts_by_split"],
            },
            "CAMUS": {
                "basis": "official database_split/subgroup_{training,validation,testing}.txt",
                "mapping": {"training": "train", "validation": "val", "testing": "test"},
                "granularity": "patient",
                "patient_counts": audits["CAMUS"]["official_split_patients"],
            },
            "SegRWMA": {
                "basis": "SELF-DEFINED patient-level split（无官方 split 文件；非官方）",
                "mapping": {},
                "granularity": "patient",
                "seed": B.SEGRWMA_SPLIT_SEED,
                "protocol": audits["SegRWMA"]["self_defined_split"]["protocol"],
                "patient_counts_at_extraction": audits["SegRWMA"]["self_defined_split"]["patients_by_split"],
                "patient_counts_final": seg_patient_counts_final,
                "sequence_counts": audits["SegRWMA"]["self_defined_split"]["sequences_by_split"],
                "note": "同一患者全部序列/帧同一 split；如官方后续发布划分需重新对齐；最终患者数 < 194 是因 4 名患者全部抽中帧为空白/常数帧被构建期 QC 排除（patient81/112/130/166）",
            },
            "EchoNet-Dynamic": {
                "basis": "official FileList.csv Split column",
                "mapping": {"TRAIN": "train", "VAL": "val", "TEST": "test"},
                "granularity": "video (hashed FileName)",
                "video_counts": audits["EchoNet-Dynamic"]["official_split_rows"],
            },
            "EchoNet-LVH": {
                "basis": "official MeasurementsList.csv split column（每视频所有行一致）",
                "mapping": {},
                "granularity": "video (HashedFileName)",
                "video_counts": audits["EchoNet-LVH"]["official_split_videos"],
            },
            "splits_output": B.SPLITS,
        },
        "frame_sampling_protocol": {
            "k_frames": B.K_FRAMES,
            "rule_name": "uniform_center_k3",
            "formula": "idx_j = floor((j + 0.5) * N / 3), j = 0,1,2; if N < 3: all frames 0..N-1（不复制）",
            "index_base": 0,
            "applies_to": ["EV9V", "CAMUS", "SegRWMA", "EchoNet-Dynamic", "EchoNet-LVH"],
            "static_sources": "无（v1.1.0 起 CAMUS 亦从 half_sequence 多帧序列抽帧；ED/ES 静态帧不单独纳入，因其为 half_sequence 首/尾帧）",
            "camus_source_file": "database_nifti/patientXXXX/patientXXXX_{2CH,4CH}_half_sequence.nii.gz (H,W,T)，T=10–42（1,000 条序列，3,000 帧）",
            "timestamp_policy": "EV9V 按 README 声明 30 fps 记录 timestamp_sec=frame_index/30；EchoNet-Dynamic 按 FileList.FPS 记录；CAMUS/SegRWMA/EchoNet-LVH 未使用/不可靠的来源帧率，timestamp_sec=null（保留 frame_index 与 n_frames；CAMUS frame_index 为 half_sequence 内 0-based 序列帧顺序）",
            "split_inheritance": "同一 cine/序列/患者派生全部帧继承同一 split；不随机分散",
        },
        "counts": counts,
        "exclusions": exclusions,
        "patient_overlap_audit": patient_overlap_audit,
        "quality_audit": quality_audit,
        "limitations": [
            "EchoNet-Dynamic / EchoNet-LVH 切面为数据集级单一固定视图定义（官方数据页 + 项目数据卡），无逐样本人工切面标注列；帧级标签继承 cine 定义，属数据集定义级证据（B 级），不等同逐帧专家复核。",
            "EV9V 本地无患者 ID：官方 split 按视频隔离且 README 声称患者级，但无法独立复核患者级隔离；仅能以检查会话时间戳代理验证跨 split=0。",
            "EchoNet-Dynamic/LVH 无患者键，仅官方视频级划分；跨来源患者重叠未知，EchoNet-Dynamic 与 EchoNet-LVH 同属 Stanford 体系患者交叉未排除；评测应分来源分层报告。",
            "SegRWMA 无官方 split，当前 train/val/test 为按患者 ID 自建（seed=20261227）；非官方划分，覆盖 2D B-mode 子集 194 患者/529 序列。",
            "类别与来源不均衡：EchoNet 两源贡献绝大多数 PLAX/A4C；A3C 仅来自 SegRWMA；A5C/SC4C/PMPALA/PSAX_MV/PSAX_PM/PSAX_APICAL 仅来自 EV9V；未做复制/过采样平衡。",
            "EchoVQA 全部条目隔离未纳入（混合标签、无 LICENSE、own 上游/患者键不明、QA 由 GPT-4o 生成）；不得从 QA 文本或模型输出反推切面。",
            "PSAX 三层面类别（PSAX_MV/PSAX_PM/PSAX_APICAL）采用 EV9V 细分标签；EV9V 的 PASA 为未注层面的泛化 PSAX 类，已排除（269 视频 / 37,248 帧），详见 psax_label_source_and_exclusion_reason。",
            "未做人工逐图医学复核；自动 QC 仅验证 schema、可读性、尺寸、哈希与来源审计一致性。",
            "EV9V 原始 JPEG 为 320×240 带设备 UI 的帧；不同来源分辨率差异大（112×112 ～ 1181×973；CAMUS 内部 74 种、EchoNet-LVH 8 种、SegRWMA 2 种、EchoNet-Dynamic 固定 112×112、EV9V 固定 320×240），本数据集保留原始派生尺寸不做统一缩放；统一尺寸处理在下游 DataLoader/模型图像处理器中按等比例缩放+padding 实现，详见 downstream_preprocessing_protocol。",
            "SegRWMA 上游数据存在内容缺陷：抽样帧中检出 42 张全黑/常数空白帧（跨患者/跨视图同哈希），以及 patient26↔27（A3C/A4C）与 patient102↔103（A4C）整段序列抽帧字节完全相同的疑似重复患者记录；已按内容哈希去重（保留 test 侧副本）并排除空白帧，但无法排除未被抽中帧的其他上游重复或患者 ID 错标。",
            "CAMUS 采样口径（v1.1.0 更新）：从每位患者 2CH/4CH 的 half_sequence（ED→ES 收缩期多帧序列，T=10–42）按 uniform_center_k3 抽 3 帧，共 3,000 条（2CH 1,500 / 4CH 1,500）；不再单独纳入 ED/ES 静态帧（ED/ES 为 half_sequence 的首/尾帧，同时纳入会重复）。新 CAMUS 抽帧无空白帧、无哈希重复，与全库其他来源无哈希交叉重复；原静态帧上游 patient0033_4CH_ED↔patient0068_4CH_ED 同哈希问题不再影响本轮抽样。",
        ],
        "downstream_preprocessing_protocol": {
            "status": "已确认原则；本数据集构建阶段不执行统一缩放，图像保持原始派生分辨率",
            "principles": [
                "原始图像保持不变：不覆盖、不重编码 derived_media 下图像，所有尺寸变换在读取后在线完成。",
                "T1 的统一尺寸处理放在 DataLoader / 模型图像处理器中：数据集层不做 resize。",
                "优先采用等比例缩放 + Padding，而不是直接拉伸或中心裁剪。",
                "224、336、448 作为验证集对照实验的候选尺寸。",
                "最终选择需要结合 Qwen3-VL 的视觉处理机制和精细切面分类结果。",
                "保留来源分组评估，不能把统一分辨率等同于消除数据来源偏差。",
            ],
            "candidate_input_sizes": [224, 336, 448],
            "resize_policy": "aspect-preserving resize + padding（不直接拉伸、不中心裁剪）",
            "selection_basis": "在 val 上对照 224/336/448；结合 Qwen3-VL 视觉 token/patch 网格与动态分辨率机制、10 类精细切面 Macro-F1、逐类 Recall 与混淆矩阵；test 仅用于最终冻结配置的一次性评测",
            "evaluation_policy": "统一分辨率后仍按 source_dataset 分层报告 Accuracy / Macro-F1 / 逐类指标，不得把统一尺寸等同于消除来源域偏差",
            "resolution_record": "counts.resolution_by_source 记录各来源原始派生分辨率分布（来自逐图像像素尺寸检测）",
        },
        "open_questions_for_user_or_physician": [
            "是否需要人工抽检 EchoNet-Dynamic（A4C）/ EchoNet-LVH（PLAX）抽帧样本，确认无切面混杂或伪影帧影响；本轮未做人工视觉核验。",
            "SegRWMA 自建患者级划分是否接受，或等待项目方提供/确认官方划分。",
            "EchoVQA 若未来补齐 LICENSE/患者键与逐样本专家视图金标准，可另行审计加入；当前隔离。",
        ],
        "psax_label_source_and_exclusion_reason": PSAX_REASON,
        "code_commit_or_version": B.CODE_VERSION,
        "code_sha256": code_sha,
        "build_timestamp": build_ts,
    }

    META_DIR.mkdir(parents=True, exist_ok=True)
    label_schema = build_label_schema()
    with open(META_DIR / "label_schema.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(label_schema, f, ensure_ascii=False, indent=2)
        f.write("\n")
    with open(META_DIR / "dataset_info.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(dataset_info, f, ensure_ascii=False, indent=2)
        f.write("\n")
    readme = build_readme(dataset_info, label_schema)
    with open(README_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write(readme)
    print(f"assemble done: total={len(samples)} acceptance={acceptance} elapsed={round(time.time()-t0,1)}s", flush=True)
    return {
        "total": len(samples),
        "acceptance": acceptance,
        "checks": checks,
    }


if __name__ == "__main__":
    assemble()