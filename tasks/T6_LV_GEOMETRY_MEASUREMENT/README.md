# T6. LV_GEOMETRY_MEASUREMENT —— 左室几何结构定量测量

> 规范依据：`D:\超声数据集\V1\心脏超声统一QA_VQA任务定义与标注规范_v0.4.4.md`（文件名 v0.4.4；正文标题 v0.4.3，版本不一致见 `../../docs/version_decision.md`）。
> 本文件状态：**Stage 1 已构建 EchoNet-LVH 子集（23,189 组 / 46,650 条测量行）**；下文区分"已核验"与"尚未核验"。

## Stage 1 构建结果（2026-12-26）

- 任务 JSONL：`indexes/lv_geometry_measurement.jsonl` — **23,189** 条（按 `视频 × 相位(ED/ES) × Frame` 聚合，每组 1–3 个测量；train 20,233 / val 2,273 / test 683；ED 11,882 / ES 11,307）。
- 输入：`K03_ECHONET_LVH:EchoNet-LVH.zip::<BatchN>/<HashedFileName>.avi` + `frame_index`。
- 目标：`{"frame_index":F,"phase":"ED|ES","measurements":[{"calc":"IVSd|...","name":"...","value_mm":<float>,"keypoints":[[x1,y1],[x2,y2]]}]}`；`value_mm = CalcValue×10`（provisional，单位待核）；`keypoints` 按 `Width/Height` 归一化，顺序 `(X1,Y1)→(X2,Y2)`。
- 标签性质：E2 临床工作流测量（注册超声技师 + 三级超声医师审核）；不是结构轮廓/mask，本任务不把卡尺线转成结构 bbox。
- 数据质量：原始 46,699 行 → **剔除 49 行 / 13 视频**（`Frames` 非数值 12 行，疑似 PHI，已脱敏不复发；`FPS` 为空 37 行）→ 有效 46,650 行 / 11,987 视频。**未复制未脱敏原表**；`annotations/original_labels/EchoNet-LVH/MeasurementsList_sanitized.csv` 为脱敏副本（`[REDACTED_SUSPECTED_PHI]`）。
- 审计：`audits/quality_audit.md` / `.json`；映射：`annotations/normalized_labels/measurement_mapping.csv`；split：`splits/EchoNet-LVH_official_split.csv`。
- 待核：CalcValue 单位（cm→mm 为 provisional）；d/s→ED/ES 相位映射按原始命名后缀；无患者键（官方 split 为准）；12 行疑似 PHI 需向数据发布方报告。

## 1. Task ID 和名称

- Task ID：`LV_GEOMETRY_MEASUREMENT`
- 名称：左室几何结构定量测量
- 优先级：P0

## 2. 任务目标

从 PLAX 动态影像中定位测量位置并估计室间隔、左室内径和左室后壁尺寸，学习超声测量几何，而非复述 Excel 字段。

## 3. 输入形式

- 单 Cine / 指定帧（规范主要粒度 `single_cine`；PLAX 胸骨旁长轴）。
- 规范示例问题：`请在该胸骨旁长轴视频的舒张末期测量室间隔厚度、左室内径和左室后壁厚度。`

## 4. 输出形式

- 各测量值（mm）+ 测量关键点/线段坐标 + 对应帧索引（是否全部可输出取决于本地监督核验结果）。
- 评估：各指标 MAE、关键点误差、测量线段长度误差；按 ED/ES 分开报告。
- 约束：必须遵循数据集原有测量定义与时相；不得将单一厚度阈值直接转化为 LVH 诊断（临床分级另设任务且需标准与专家标签）。

## 5. 规范定义的监督信号

- EchoNet-LVH：PLAX 视频中的 IVS、LVID、LVPW 临床测量，由注册超声技师在临床工作流中测量、经三级超声医师审核（E2）。
- 数值标签可靠，**不等于**几何定位监督完整：本任务"待核验"——在本地版本逐项确认前，不能假定每个样本都同时具备可直接训练的关键点坐标、测量线段端点、准确帧索引及完整 ED/ES 配对。
- 最小任务：视频/指定帧 → IVS、LVID、LVPW 数值回归；若本地文件确实包含坐标/线段和帧关联，再扩展为"数值 + 几何定位"联合任务。

## 6. 证据强度

**强**（规范 T6 监督可用性评估）。

## 7. 监督完整度

**待核**（规范口径：上述项目核实前不评为"较完整"）。

## 8. 关联数据源

| 数据源 | 逻辑数据源 ID | 角色 |
|---|---|---|
| EchoNet-LVH 左室肥厚超声心动图数据集 | `K03_ECHONET_LVH` | 主数据源（PLAX、IVSd/LVPWd/LVIDd 等测量） |

## 9. 当前可用性

**有条件构建**（规范原文口径）。

## 10. 已核验事项

- EchoNet-LVH 本地为未解压 zip（73.79 GB，12,005 个成员）；压缩包内 `MeasurementsList.csv` 可读。
- `MeasurementsList.csv`：46,699 行、12,000 个唯一 `HashedFileName`；列：`HashedFileName,Calc,CalcValue,Frame,X1,X2,Y1,Y2,Frames,FPS,Width,Height,split`。
- `Calc` 6 种及计数：`IVSd` 11,756、`LVPWd` 11,746、`LVIDd` 11,807、`LVIDs` 11,312、`LVPWs` 46、`IVSs` 32。
- `split` 列分布（按测量行计）：train 40,756 / val 4,579 / test 1,364。
- 每视频测量行数 1–11 不等（3 行 634、4 行 10,852、6 行 55、5 行 58、1 行 287、2 行 67、7 行 31、8 行 15、11 行 1）——覆盖面不齐。
- `X1,X2,Y1,Y2` 是**测量卡尺线端点坐标**（示例：IVSd 的 X1=634,X2=659,Y1=314,Y2=286；Width=1024,Height=768），**不是**逐结构关键点真值；`Frame` 为该条测量的帧号。
- 规范口径提醒：不可把壁厚单值阈值直接转为 LVH 诊断。

## 11. 尚未核验事项

- `CalcValue` 的单位与缩放（mm? cm? 需核 README/数据卡或数值分布确认；不得擅自假定）。
- 四项主测量（IVSd/LVPWd/LVIDd/LVIDs）的 ED/ES 时相定义与 `Frame` 的对应；`Frames`、`FPS`、`Width`、`Height` 的字段语义。
- 每个样本是否同时具备完整关键点/线段与 ED/ES 配对（决定"几何定位"能否成立）。
- 视频解压后 `HashedFileName` 与实际视频名映射。
- 官方 split 的患者级隔离依据（CSV 无患者 ID 字段可见）。
- 规范 T6 的"监督完整度：待核"维持不变，直至上述项目完成。

## 12. 后续数据构建注意事项

- 先做"视频/指定帧 → 数值回归"最小任务，严格按原始测量定义和时相构建。
- 若后续扩展"数值 + 几何定位"，必须先固定卡尺线端点/关键点的坐标语义与派生规则并记录；不得把卡尺线当作轮廓真值。
- 测试集按官方划分，不得把训练标签覆盖情况外推到测试集。
- 不得将单一厚度阈值转化为 LVH 病因诊断。
- 原始标签（`annotations/original_labels/`）与标准化标签分离；不覆盖原始 CSV。

## 13. 对应规范文档章节

- §2.1 核心任务总表（`LV_GEOMETRY_MEASUREMENT`）
- §3 T6 `LV_GEOMETRY_MEASUREMENT`（含监督可用性评估与"关键区分"）
- §4.1 公开数据集（EchoNet-LVH 行）
- §5.2 输出 schema（连续测量）
- §6.2 证据等级（E2）
- §8 Stage 1
