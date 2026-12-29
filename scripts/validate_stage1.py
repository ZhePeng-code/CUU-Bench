# -*- coding: utf-8 -*-
"""Stage 1 产物一致性校验（只读）。输出 docs/stage1_validation.json 并打印摘要。"""
import collections
import json
import os
import re

from stage1_common import ROOT, task_dir, write_json

TASKS = [
    ("T1_VIEW_CLASSIFICATION", "indexes/view_classification.jsonl", "VIEW_CLASSIFICATION"),
    ("T3_ANATOMY_GROUNDING", "indexes/anatomy_grounding.jsonl", "ANATOMY_GROUNDING"),
    ("T5_LV_FUNCTION_ESTIMATION", "indexes/lv_function_estimation.jsonl", "LV_FUNCTION_ESTIMATION"),
    ("T6_LV_GEOMETRY_MEASUREMENT", "indexes/lv_geometry_measurement.jsonl", "LV_GEOMETRY_MEASUREMENT"),
]
REQUIRED_KEYS = {"sample_id", "task_id", "source_dataset", "input", "question", "target", "split"}
ABS_RE = re.compile(r"(?:^|[^A-Za-z0-9_])[A-Za-z]:[\\/]")
T1_LABELS = {"PLHLA", "PASA", "PMPALA", "PMVLSA", "PPMLSA", "PMASA", "A4C", "A5C", "SC4C"}
T3_CLASSES = {"LV_cavity", "Myocardium", "LA"}
T6_CALCS = {"IVSd", "LVIDd", "LVPWd", "IVSs", "LVIDs", "LVPWs"}


def load_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def add_err(errs, msg):
    errs.append(msg)


def main():
    out = {"tasks": {}, "ok": True}
    all_errs = []
    task_summaries = {}
    for tdir_name, rel, expected_task_id in TASKS:
        p = os.path.join(task_dir(tdir_name), rel)
        errs = []
        rows = load_jsonl(p)
        keysets = collections.Counter(frozenset(r.keys()) for r in rows)
        sids = [r["sample_id"] for r in rows]
        if len(sids) != len(set(sids)):
            add_err(errs, f"duplicate sample_id: {len(sids)-len(set(sids))}")
        bad_keys = sum(1 for r in rows if set(r.keys()) != REQUIRED_KEYS)
        if bad_keys:
            add_err(errs, f"rows with unexpected key set: {bad_keys}")
        bad_task = sum(1 for r in rows if r["task_id"] != expected_task_id)
        if bad_task:
            add_err(errs, f"wrong task_id rows: {bad_task}")
        bad_split = sum(1 for r in rows if r["split"] not in ("train", "val", "test"))
        if bad_split:
            add_err(errs, f"invalid split rows: {bad_split}")
        abs_hits = 0
        for r in rows:
            s = json.dumps(r, ensure_ascii=False)
            if ABS_RE.search(s):
                abs_hits += 1
        if abs_hits:
            add_err(errs, f"absolute-path-like strings in rows: {abs_hits}")

        by_split = collections.Counter(r["split"] for r in rows)
        by_source = collections.Counter(r["source_dataset"] for r in rows)

        # Task-specific
        if expected_task_id == "VIEW_CLASSIFICATION":
            bad_lbl = sum(1 for r in rows if r["target"].get("label") not in T1_LABELS or not r["target"].get("label_name"))
            if bad_lbl: add_err(errs, f"invalid T1 targets: {bad_lbl}")
            groups = collections.defaultdict(set)
            for r in rows:
                vid = r["sample_id"][len("T1_EV9V_"):]
                groups[vid].add(r["split"])
            leak = sum(1 for v in groups.values() if len(v) > 1)
            if leak: add_err(errs, f"T1 video cross-split: {leak}")
            extra = f"T1 videos={len(groups)} cross_split={leak} bad_labels={bad_lbl}"

        elif expected_task_id == "ANATOMY_GROUNDING":
            bad_t = 0; bad_bbox = 0
            groups = collections.defaultdict(set)
            for r in rows:
                objs = r["target"].get("objects", [])
                if len(objs) != 1 or objs[0].get("class") not in T3_CLASSES:
                    bad_t += 1
                    continue
                b = objs[0]["bbox"]
                if not (len(b) == 4 and 0 <= b[0] < b[2] <= 1 and 0 <= b[1] < b[3] <= 1):
                    bad_bbox += 1
                if r["source_dataset"] == "CAMUS":
                    pid = r["sample_id"].split("_")[2]
                    groups[("CAMUS", pid)].add(r["split"])
                elif r["source_dataset"] == "EchoNet-Dynamic":
                    vid = r["sample_id"][len("T3_ECHONET_DYNAMIC_"):].rsplit("_f", 1)[0]
                    groups[("ECHO", vid)].add(r["split"])
            leak = sum(1 for v in groups.values() if len(v) > 1)
            if bad_t: add_err(errs, f"T3 bad targets: {bad_t}")
            if bad_bbox: add_err(errs, f"T3 bad bbox: {bad_bbox}")
            if leak: add_err(errs, f"T3 groups cross-split: {leak}")
            extra = f"T3 bad_targets={bad_t} bad_bbox={bad_bbox} groups={len(groups)} cross_split={leak}"

        elif expected_task_id == "LV_FUNCTION_ESTIMATION":
            bad_v = 0; leak = 0; formula = 0.0
            groups = collections.defaultdict(set)
            for r in rows:
                t = r["target"]
                ef, edv, esv = t.get("EF_percent"), t.get("EDV_ml"), t.get("ESV_ml")
                if not all(isinstance(x, (int, float)) and x > 0 for x in (ef, edv, esv)) or not (edv > esv):
                    bad_v += 1
                else:
                    formula = max(formula, abs((edv - esv) / edv * 100 - ef))
                vid = r["sample_id"][len("T5_ECHONET_DYNAMIC_"):]
                groups[vid].add(r["split"])
            leak = sum(1 for v in groups.values() if len(v) > 1)
            if bad_v: add_err(errs, f"T5 bad values: {bad_v}")
            if leak: add_err(errs, f"T5 video cross-split: {leak}")
            extra = f"T5 bad_values={bad_v} videos={len(groups)} cross_split={leak} formula_maxerr={formula:.2e}"

        elif expected_task_id == "LV_GEOMETRY_MEASUREMENT":
            bad_t = 0; bad_kp = 0; leak = 0; dupkey = 0; nmeasure = 0
            groups = collections.defaultdict(set)
            keys = set()
            for r in rows:
                t = r["target"]
                inp = r["input"]
                if t.get("frame_index") != inp.get("frame_index") or t.get("phase") not in ("ED", "ES"):
                    bad_t += 1
                ms = t.get("measurements", [])
                nmeasure += len(ms)
                if not ms: bad_t += 1
                for m in ms:
                    if m.get("calc") not in T6_CALCS or not (m.get("value_mm", 0) > 0):
                        bad_t += 1
                    kps = m.get("keypoints", [])
                    if len(kps) != 2 or any(not (0 <= q[0] <= 1 and 0 <= q[1] <= 1) for q in kps):
                        bad_kp += 1
                vid = r["sample_id"][len("T6_ECHONET_LVH_"):].rsplit("_", 2)[0]
                groups[vid].add(r["split"])
                k = (vid, t.get("phase"), t.get("frame_index"))
                if k in keys: dupkey += 1
                keys.add(k)
            leak = sum(1 for v in groups.values() if len(v) > 1)
            if bad_t: add_err(errs, f"T6 bad targets: {bad_t}")
            if bad_kp: add_err(errs, f"T6 bad keypoints: {bad_kp}")
            if leak: add_err(errs, f"T6 video cross-split: {leak}")
            if dupkey: add_err(errs, f"T6 duplicate (video,phase,frame): {dupkey}")
            extra = f"T6 bad_targets={bad_t} bad_kp={bad_kp} videos={len(groups)} cross_split={leak} dupkey={dupkey} measurements={nmeasure}"

        d = {
            "rows": len(rows),
            "by_split": dict(by_split),
            "by_source": dict(by_source),
            "key_set_dist": {"".join(sorted(k)): v for k, v in keysets.items()},
            "errors": errs,
            "extra": extra,
        }
        out["tasks"][tdir_name] = d
        task_summaries[tdir_name] = d
        all_errs.extend([f"{tdir_name}: {e}" for e in errs])
        print(f"{tdir_name}: rows={len(rows)} by_split={dict(by_split)} by_source={dict(by_source)} errors={len(errs)} | {extra}")
        for e in errs:
            print("   ERR:", e)

    out["ok"] = not all_errs
    out["all_errors"] = all_errs
    write_json(os.path.join(ROOT, "docs", "stage1_validation.json"), out)
    print("OVERALL", "PASS" if out["ok"] else "FAIL")


if __name__ == "__main__":
    main()
