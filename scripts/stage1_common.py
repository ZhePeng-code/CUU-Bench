# -*- coding: utf-8 -*-
"""Stage 1 公共工具：数据根解析、安全 JSONL/CSV 输出、NIfTI 2D 读取、哈希。

约束：
- 只读取原始数据；不复制原始图像/视频/DICOM。
- 样本中只写逻辑数据源 ID + 数据源内相对路径（禁止绝对路径）。
- 使用 configs/data_roots.yaml 的 active_profile 解析物理根目录。
"""
import csv
import gzip
import hashlib
import json
import os
import struct

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(ROOT, "configs", "data_roots.yaml")
REGISTRY_PATH = os.path.join(ROOT, "docs", "source_registry.csv")


def load_config():
    with open(CONFIG_PATH, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    profile = cfg["profiles"][cfg["active_profile"]]
    return cfg, profile


def load_registry():
    with open(REGISTRY_PATH, encoding="utf-8-sig", newline="") as f:
        return {r["source_id"]: r for r in csv.DictReader(f)}


def source_root(source_id, profile=None, registry=None):
    if profile is None:
        _, profile = load_config()
    if registry is None:
        registry = load_registry()
    row = registry[source_id]
    root_key = row["data_root_key"]
    if not root_key or root_key not in profile:
        raise KeyError(f"source {source_id} has no valid data_root_key: {root_key!r}")
    return os.path.normpath(os.path.join(profile[root_key], row["local_relpath"]))


def task_dir(task_name):
    return os.path.join(ROOT, "tasks", task_name)


def media_ref(source_id, relpath):
    """media_ref = '<source_id>:<relative path within source root root>'."""
    return f"{source_id}:" + relpath.replace("\\", "/")


def write_csv(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")


def write_text(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_nii_2d(path):
    """极简 NIfTI-1 单帧读取器（无需 nibabel）。返回 (array(H,W), meta)。

    轴序：dim[1]=W（x，列），dim[2]=H（y，行）；reshape 为 (H, W)。
    """
    with gzip.open(path, "rb") as f:
        b = f.read()
    dim = struct.unpack_from("<8h", b, 40)
    dt = struct.unpack_from("<h", b, 70)[0]
    bp = struct.unpack_from("<h", b, 72)[0]
    off = int(struct.unpack_from("<f", b, 108)[0])
    typemap = {2: "u1", 4: "i2", 8: "i4", 16: "f4", 64: "f8", 256: "i1", 512: "u2"}
    if dt not in typemap:
        raise ValueError(f"unsupported NIfTI datatype {dt} in {path}")
    if dim[0] not in (2, 3):
        raise ValueError(f"expected 2D/3D single-volume nifti, got dim0={dim[0]} in {path}")
    W, H = int(dim[1]), int(dim[2])
    arr = np.frombuffer(
        b, dtype=np.dtype(typemap[dt]).newbyteorder("<"), count=W * H, offset=off
    ).reshape(H, W)
    meta = {"width": W, "height": H, "datatype": dt, "bitpix": bp, "vox_offset": off}
    return arr, meta
