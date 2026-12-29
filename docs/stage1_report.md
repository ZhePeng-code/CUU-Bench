# Stage 1 构建报告（v0.4.4 · 强证据视觉任务）

- 日期：2026-12-26
- 范围：规范 §8 Stage 1 中属于本轮七个强证据任务的部分：T1 / T3 / T5 / T6。
- 结果：4 个任务索引共 **64,380** 条样本，含标签映射、官方 split、原始标签副本/引用、质量审计与校验结果。
- 约束遵守：未复制任何原始图像/视频/DICOM/nii 媒体；样本无本机绝对路径；未修改/移动原始数据；未训练/推理。

## 1. 交付总表

| 任务 | JSONL（`indexes/`） | 样本数 | split（train/val/test） | 主要数据源 |
|---|---:|---:|---|---|
| T1 `VIEW_CLASSIFICATION` | `view_classification.jsonl` | 5,138 | 3,683 / 567 / 888 | EV9V（单 Cine 视频级） |
| T3 `ANATOMY_GROUNDING` | `anatomy_grounding.jsonl` | 26,023 | 19,702 / 3,171 / 3,150 | CAMUS 6,000 + EchoNet-Dynamic 20,023 |
| T5 `LV_FUNCTION_ESTIMATION` | `lv_function_estimation.jsonl` | 10,030 | 7,465 / 1,288 / 1,277 | EchoNet-Dynamic |
| T6 `LV_GEOMETRY_MEASUREMENT` | `lv_geometry_measurement.jsonl` | 23,189 | 20,233 / 2,273 / 683 | EchoNet-LVH（23,189 组 / 46,650 测量行） |

样本字段严格遵守规范 §6.1 最小字段：`sample_id`、`task_id`、`source_dataset`、`input`、`question`、`target`、`split`（无额外标签来源/粒度等样本级附加字段；数据集级说明放在 `metadata/` 与审计中）。

媒体引用约定：`<source_id>:<数据源内相对路径>`；归档成员写作 `<archive_relpath>::<member_path>`（例：`N02_EV9V:Videos.tar::Videos/<name>.mp4`）。解析根由 `configs/data_roots.yaml` + `docs/source_registry.csv` 提供，样本内无绝对路径。

## 2. 逐任务详情

### T1 VIEW_CLASSIFICATION（EV9V · 单 Cine 视频级）
- 数据：EV9V `raw/{train,validation,test}_labeled.txt` + `Videos.tar` 成员清单；9 类专家视频级切面标签。
- 样本：**5,138**；`input.media_ref="N02_EV9V:Videos.tar::Videos/<video>.mp4"`；`target={"label":code,"label_name":zh}`。
- 标签映射：`annotations/normalized_labels/view_label_mapping.csv`（9 类；英文名逐字来自 `raw/README.md`，中文直译，PASA 原文未注明短轴水平）。
- 原始标签副本：`annotations/original_labels/EV9V/*.txt`（字节级）。
- split：`splits/EV9V_official_split.csv`；官方 3,683/567/888；跨 split 视频 **0**。
- 审计：标签 5,138 = tar 内 mp4 5,138，缺失/多余均 0；重复 sample_id 0；类别分布见 `audits/quality_audit.json`（PLHLA 1,580 最多、SC4C 250 最少，存在类不平衡）。
- 未做：EV9V `Images.tar`（910,579 帧）单图与多图逐图形态未构建（需受控抽帧并保证同视频帧同 split）。

### T3 ANATOMY_GROUNDING（CAMUS + EchoNet-Dynamic）
**CAMUS（mask → bbox，E4 派生）**
- 500 患者、官方患者级 split 400/50/50（已读 `database_split/subgroup_*.txt`）；2,000 张 ED/ES 单帧 × 3 类 = **6,000** 样本。
- 标签：`*_gt.nii.gz` float32，实测标签 `{0,1,2,3}`；按 README §5：1=LV_cavity、2=Myocardium、3=LA。2,000 帧全部含 3 类（类缺失 0）。
- 规则：`np.where(mask==k)` 像素范围；`x0=min_col/W, x1=(max_col+1)/W, y0=min_row/H, y1=(max_row+1)/H`；W=549、H=389（`dim[1]`/`dim[2]`）。
- 输入：`K01_CAMUS:database_nifti/<patient>/<patient>_<view>_<phase>.nii.gz`（image，不是 gt）。
- split 计数：train 4,800 / val 600 / test 600（患者级，无重叠）。

**EchoNet-Dynamic（描记端点 → bbox）**
- `FileList.csv` 10,030 视频；`VolumeTracings.csv` 425,010 行 / 10,025 视频 / 20,050 个 `(视频, Frame)`。
- 官方数据页说明：描记是成对的短轴/长轴径线端点（心内膜描记），不是闭合轮廓；本任务以全部端点包围盒作为 LV_cavity bbox（`min/max(X)/FrameWidth/Height`，端点连续坐标，无 +1 像素）。
- 排除：① 1 个描记视频不在 FileList（2 帧）；② 25 帧存在端点越界（涉 22 视频）。有效 **20,023** 样本。
- split：train 14,902 / val 2,571 / test 2,550；同一视频跨 split = 0；每视频所有帧保留同一官方 split。
- 未纳入：EchoNet-LVH（卡尺线端点非轮廓 → 留 T6）、SegRWMA（二值 mask 语义待核）、U2-Bench（candidate/许可）。

### T5 LV_FUNCTION_ESTIMATION（EchoNet-Dynamic）
- 数据：`FileList.csv` 10,030 行；EF/EDV/ESV 全有值（无缺失）；全部 10,030 视频存在于 zip。
- 样本：**10,030**；`input.media_ref="K02_ECHONET_DYNAMIC:EchoNet-Dynamic.zip::EchoNet-Dynamic/Videos/<FileName>.avi"`。
- `target`: `EF_percent` / `EDV_ml` / `ESV_ml`（原值 float），**EF=(EDV-ESV)/EDV×100 最大误差 6.6e-8**；EF 6.91–96.97；EDV 12.62–695.04；ESV 4.35–612.49。
- split：train 7,465 / val 1,288 / test 1,277；无重复 FileName；视频跨 split 0。
- 原始标签副本：`annotations/original_labels/EchoNet-Dynamic/FileList.csv`。
- 未纳入：CAMUS EF（定义/来源/是否由专家轮廓计算未核）；私有 EF 目测弱标签。

### T6 LV_GEOMETRY_MEASUREMENT（EchoNet-LVH）
- 数据：`MeasurementsList.csv` 46,699 行 / 12,000 视频 / 6 种 Calc（IVSd/LVPWd/LVIDd/LVIDs/LVPWs/IVSs）。
- 清洗：剔除 **49 行 / 13 视频**（全部非法行所属视频无有效行）：
  - `Frames` 为非数值字符串 **12 行 / 3 视频** —— 形态疑似患者姓名（PHI），已脱敏为 `[REDACTED_SUSPECTED_PHI]`，**未复制未脱敏原表**；
  - `FPS` 为空 **37 行 / 10 视频**。
  - 剩余 **46,650** 行 / **11,987** 视频。
- 样本：按 `(视频, phase, Frame)` 聚合，**23,189** 组：
  - 组大小：1 项 11,403 / 2 项 111 / 3 项 11,675；
  - 相位：ED 11,882 / ES 11,307（由原始 Calc 后缀 d/s → ED/ES）；
  - 每帧同一 (视频,Calc) 不重复；同帧不混 ED/ES；282 组 (视频,Calc) 跨帧重复测量被保留为不同帧样本（不平均）；
  - split：train 20,233 / val 2,273 / test 683；视频跨 split 0。
- 输出：`target.frame_index` + `phase` + `measurements[{calc,name,value_mm,keypoints}]`；
  - `value_mm = CalcValue × 10`（**单位未在本地说明标注，按 cm→mm provisional**）；
  - `keypoints = [[X1/Width,Y1/Height],[X2/Width,Y2/Height]]`，顺序与原始一致。
- 原始标签：`annotations/original_labels/EchoNet-LVH/MeasurementsList_sanitized.csv`（脱敏副本）+ `PROVENANCE.md`。

## 3. 数据质量发现与风险

1. **EchoNet-LVH 疑似 PHI**：12 行 `Frames` 字段为非数值姓名样式字符串（3 个视频）；本任务已排除并脱敏，已确认 0 处出现在 `CUU-Bench-Tasks` 生成产物中。**建议向数据发布方报告**；本次未修改原始 zip。
2. **EchoNet-LVH 字段异常**：37 行 `FPS` 为空；13 视频的全部测量行被剔除（46,650/46,699 行保留）。
3. **EchoNet-Dynamic 描记数据异常**：25/20,048 帧端点越界（22 视频）；1 个描记视频不在 FileList（2 帧）。均在 T3 中排除。
4. **单位待核**：T5 的 EDV/ESV 单位名依规范 §5.2 schema（mL，原 CSV 无单位列）；T6 的 CalcValue 单位（cm→mm ×10 为 provisional）。EF=百分比、EF/EDV/ESV 公式一致已核。
5. **患者级隔离**：仅 CAMUS 能按患者 ID 验证 400/50/50 与无重叠；EV9V、EchoNet-Dynamic、EchoNet-LVH 本地无患者键，**以官方 split 为准，无法独立复核患者级隔离**（已在各审计中记录）。
6. **EchoNet-LVH 测量帧定义**：`Frame` 与 `Calc` 后缀映射来自原始字段；ED/ES 的更严格定义仍待数据提供方确认。
7. **类别不平衡**：EV9V PLHLA 1,580 vs SC4C 250；T6 ES 样本较少（11,307 vs ED 11,882）；T3 按源分别报告。

## 4. 自动化校验（`scripts/validate_stage1.py`，结果 `docs/stage1_validation.json`）

- 4 个任务全部 **PASS**：字段集合严格等于 §6.1 最小字段；`task_id`/`split` 合法；绝对路径样式字符串 **0**；重复 `sample_id` **0**；视频/患者跨 split **0**。
- T3：bbox 全在 [0,1]、x0<x1 且 y0<y1；共 10,521 个分组（CAMUS 患者 500 + EchoNet-Dynamic 视频 10,021）；跨 split 0。
- T5：10,030 视频全部在 zip、数值范围合法、EF 公式最大误差 6.56e-8。
- T6：23,189 组 / 46,650 测量；frame_index 与 input 一致；keypoints ∈ [0,1]；无重复 `(video,phase,frame)`；测量值 > 0。

## 5. 复现命令

```bash
cd D:/超声数据集/CUU-Bench-Tasks/scripts
C:/Users/30332/.workbuddy/binaries/python/envs/default/Scripts/python.exe build_t1_view_classification.py
C:/Users/30332/.workbuddy/binaries/python/envs/default/Scripts/python.exe build_t3_anatomy_grounding.py
C:/Users/30332/.workbuddy/binaries/python/envs/default/Scripts/python.exe build_t5_lv_function_estimation.py
C:/Users/30332/.workbuddy/binaries/python/envs/default/Scripts/python.exe build_t6_lv_geometry_measurement.py
C:/Users/30332/.workbuddy/binaries/python/envs/default/Scripts/python.exe validate_stage1.py
```

脚本只读原始数据；输出写入对应任务目录（覆盖同名产物）。

## 6. 本轮未做 / 待用户或数据方确认

- **未做**：T1 的帧级 `single_image` / `multi_image`；T4、T7、T11（属规范 Stage 2）；非强证据任务（T2/T8/T9/T10）；模型训练/评测；未删除/移动任何原始数据。
- **待确认**：
  1. EchoNet-LVH 疑似 PHI 字段与单位（cm→mm）；
  2. EchoNet-Dynamic EDV/ESV 单位（mL）的官方书面确认；
  3. EchoNet 各源患者级 split 依据（本地无患者键）；
  4. T3 EchoNet-Dynamic 轮廓仅依据官方页 + 规范，是否需医生结合原图复核；
  5. 是否继续构建 T1 帧级任务与 Stage 2（T4/T7/T11）。
