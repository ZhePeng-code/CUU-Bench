# T5. LV_FUNCTION_ESTIMATION —— 左室整体收缩功能定量估计

> 规范依据：`D:\超声数据集\V1\心脏超声统一QA_VQA任务定义与标注规范_v0.4.4.md`（文件名 v0.4.4；正文标题 v0.4.3，版本不一致见 `../../docs/version_decision.md`）。
> 本文件状态：**Stage 1 已构建 EchoNet-Dynamic 子集（10,030 条）**；CAMUS 补充与私有弱标签未纳入；下文区分"已核验"与"尚未核验"。

## Stage 1 构建结果（2026-12-26）

- 任务 JSONL：`indexes/lv_function_estimation.jsonl` — **10,030** 条（train 7,465 / val 1,288 / test 1,277）。
- 输入：`K02_ECHONET_DYNAMIC:EchoNet-Dynamic.zip::EchoNet-Dynamic/Videos/<FileName>.avi`。
- 目标：`{"EF_percent":<float>,"EDV_ml":<float>,"ESV_ml":<float>}`（原 FileList 值原样 float；EF 与 `(EDV-ESV)/EDV*100` 最大误差 6.6e-8）。
- 原始标签副本：`annotations/original_labels/EchoNet-Dynamic/FileList.csv`；映射：`annotations/normalized_labels/measurement_mapping.csv`；split：`splits/EchoNet-Dynamic_official_split.csv`。
- 审计：`audits/quality_audit.md` / `.json`。
- 未纳入：CAMUS EF（定义/来源/是否由专家轮廓计算未核验）；私有 EF（目测弱标签，仅候选）。
- 待核：EDV/ESV 的 mL 单位名沿用规范 §5.2 schema 与量级（原 CSV 无单位列）；无患者键，官方 split 不能本地复核患者级隔离。

## 1. Task ID 和名称

- Task ID：`LV_FUNCTION_ESTIMATION`
- 名称：左室整体收缩功能定量估计
- 优先级：P0

## 2. 任务目标

从动态影像估计左室整体收缩功能及容积参数。这与读取已提供的 EF 数值不同，属于图像到定量表型的预测任务。

## 3. 输入形式

- 单 Cine（动态视频），规范主要粒度 `single_cine`。
- 规范示例问题：`根据该段心尖四腔心视频，估计左室射血分数。`

## 4. 输出形式

- EF（%）；若数据支持，可联合输出 EDV、ESV。
- 评估：MAE、RMSE、相关系数；EF 临床区间可作为次级分层分析，但**不能把区间阈值写进问题后将简单比较当成任务**。

## 5. 规范定义的监督信号

- EchoNet-Dynamic：EF、EDV、ESV 等临床工作流测量标签；公开说明测量由注册超声技师完成并经三级超声医师审核（E2：临床工作流测量、经专家审核）。
- CAMUS：EF/容积标签作为补充，须确认标签定义、来源和是否由专家轮廓计算（当前待核）。
- 私有数据：EF 为**目测弱标签**，可作为弱监督探索，不能与公开数据的专家标注或临床测量标签混为同等级金标准，须与公开监督分开记录。
- 注意：这些数值不是逐帧人工视觉真值。

## 6. 证据强度

**强**（规范 T5 监督可用性评估）。

## 7. 监督完整度

**较完整**。

## 8. 关联数据源

| 数据源 | 逻辑数据源 ID | 角色 |
|---|---|---|
| EchoNet-Dynamic 动态超声心动图数据集 | `K02_ECHONET_DYNAMIC` | 主数据源（EF/EDV/ESV 临床测量） |
| CAMUS 心脏多结构超声分割数据集 | `K01_CAMUS` | 补充候选（定义/来源待核） |
| 私有成人心脏超声 | `PRIVATE_ECHO` | 目测 EF 弱标签（分离，不作金标准） |

## 9. 当前可用性

**可直接构建（优先 EchoNet-Dynamic）**（规范原文口径）。

## 10. 已核验事项

- EchoNet-Dynamic `FileList.csv` 10,030 行，`EF`、`EDV`、`ESV` 三列均有值（无空值；各 10,030 个不同数值）：EF 范围 6.907–96.967，EDV 范围 12.619–695.036，ESV 范围 4.351–612.490；`Split` = TRAIN 7,465 / VAL 1,288 / TEST 1,277。
- CAMUS：`database_nifti/patient0001/Info_2CH.cfg` 等 cfg 文件存在并含 `EF` 字段（示例 `EF: 54`）；官方 split 400/50/50。
- 私有 `report_cleaned_v2/patient_report_v2.csv` 1,922 行、52 列；含 `左室射血分数` 测量列（V1 阶段已核验非空分布；本骨架阶段未重复统计该列）。
- 私有版本链 v2 为递进最新版本（`report_cleaned_v2/版本说明.md`）；v2 文本清洗已删除 3,110 个多普勒依赖块。

## 11. 尚未核验事项

- EchoNet-Dynamic 的 EF/EDV/ESV **单位与定义**（是否 EF=%、容积 mL、是否由轮廓计算）；规范提到临床测量标签经审核，但本地包内无说明文件（README 不完整）。
- EchoNet-Dynamic 患者键与患者级隔离（CSV 仅见 FileName hashed）；官方 split 的患者级隔离依据待核。
- CAMUS EF/容积的**定义、来源、是否按 2CH/4CH 分别提供、是否由专家轮廓计算**；`EF` 与容积标签在 cfg 中的覆盖率。
- 私有 EF 目测标签可靠性；E/E′ 缩放转换字段级校验（规范 §4.2 已知项）。
- 私有 EF 与公开数据的数值定义一致性。

## 12. 后续数据构建注意事项

- 按 EchoNet-Dynamic 官方 train/val/test 划分进行训练和测试，报告 MAE/RMSE 等。
- CAMUS 在定义核对后单独报告或作为跨数据源补充，**不直接混合后只报一个总体分数**。
- 私有 EF 目测弱标签必须单独标记，不能与专家标注/临床测量混同。
- 不把 EF 数值标签声称为逐帧视觉人工真值；不在问题中写入阈值做简单比较。
- 同一患者/视频的帧不得跨 split。

## 13. 对应规范文档章节

- §2.1 核心任务总表（`LV_FUNCTION_ESTIMATION`）
- §3 T5 `LV_FUNCTION_ESTIMATION`（含监督可用性评估与标签属性）
- §4.1 公开数据集（EchoNet-Dynamic / CAMUS 行）
- §4.2 私有数据（EF 为目测弱标签）
- §5.2 输出 schema（连续测量）
- §6.2 证据等级（E2 / 弱标签）
- §8 Stage 1
