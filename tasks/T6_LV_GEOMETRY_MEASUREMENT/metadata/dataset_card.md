# T6 · LV_GEOMETRY_MEASUREMENT —— 数据卡（Stage 1）

- 任务：左室几何结构定量测量（规范 §3 T6），输入 PLAX 单 Cine 的指定帧，输出测量值 + 线段端点 + 帧索引。
- 数据源：EchoNet-LVH（`K03_ECHONET_LVH`，Stanford Research Use Agreement）。
- 媒体引用：`K03_ECHONET_LVH:EchoNet-LVH.zip::Batch{N}/<HashedFileName>.avi`（原视频不复制）。
- 原始测量：`MeasurementsList.csv`（注册超声技师测量 + 三级超声医师审核）：
  `Calc ∈ {IVSd,LVPWd,LVIDd,LVIDs,LVPWs,IVSs}`；`CalcValue`；`Frame`；`X1,X2,Y1,Y2`（卡尺线两端点）；`Width,Height`。
- 样本：`indexes/lv_geometry_measurement.jsonl`，**23189** 行，按 `(HashedFileName, phase, Frame)` 聚合；每组 1–3 个测量项。
  - `sample_id`: `T6_ECHONET_LVH_<video>_<ED|ES>_f<frame>`
  - `input`: `{"media_ref": "...zip::BatchN/<video>.avi", "frame_index": <int>}`
  - `question`: 请在该胸骨旁长轴视频的第 <frame> 帧，测量并返回以下指标及其测量线段端点：<指标列表>。
  - `target`:
    ```json
    {"frame_index": 94, "phase": "ED", "measurements": [
      {"calc": "IVSd", "name": "室间隔舒张末期厚度", "value_mm": 8.381, "keypoints": [[x1,y1],[x2,y2]]}
    ]}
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
