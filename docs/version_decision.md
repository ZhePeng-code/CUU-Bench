# 版本决策记录（version_decision）

- 生成日期：2026-12-26
- 原则：**只记录事实与影响，不擅自判断哪个版本"正确"，不修改规范原文，不混用版本。**

## 1. 规范文件版本核验

| 项 | 实测值 |
|---|---|
| 本轮读取文件 | `D:\超声数据集\V1\心脏超声统一QA_VQA任务定义与标注规范_v0.4.4.md` |
| 文件字节数 | 63,968 |
| SHA-256 | `069a101f5e5ff2a8efcd566ca22dd7cd001732573eb27e6b78dac81c7caadaaf` |
| 文件名版本标识 | `v0.4.4` |
| 正文标题（第 1 行） | `# 心脏超声统一 QA / VQA 任务定义与标注规范 v0.4.3` |
| 正文日期（第 6 行） | `2026-12-26` |
| 正文修订说明（第 7 行） | "v0.4.3 在保留 v0.4.2 任务定义与样本字段的基础上，增加各任务的证据强度、监督完整度和当前可用性评估。" |
| 是否发现版本不一致 | **是**（文件名 v0.4.4 ≠ 正文标题/修订说明 v0.4.3） |

**本轮决策：**

1. 不判定 v0.4.4 或 v0.4.3 哪个正确，不修改原文，不重命名/复制规范文件。
2. 以该文件**实际读取到的正文内容**作为本轮唯一任务定义依据；引用时标注"规范文件 v0.4.4（正文标题 v0.4.3）"。
3. 将"文件名与正文版本号不一致"记为**待用户/规范作者确认事项**（见 §5），后续若确认有另一份 v0.4.4 正文，应整体重新审计。
4. 未发现第二份不同的 v0.4.4 规范文件（`D:\超声数据集\V1\` 中只有此一份 v0.4.4 文件名文档与一份 v0.3.1 历史文档）。

## 2. 强证据任务清单核验（规范 vs 预期）

| 预期清单（任务书） | 规范正文实际证据强度 | 规范正文监督完整度 | 当前可用性 | 一致性 |
|---|---|---|---|---|
| T1 `VIEW_CLASSIFICATION` | 强 | 较完整 | 可直接构建（完成本地版本核验后启动） | 一致 |
| T3 `ANATOMY_GROUNDING` | 强 | 部分 | 有条件构建 | 一致 |
| T4 `CARDIAC_PHASE_LOCALIZATION` | 强 | 较完整 | 可直接构建（按原始标签定义） | 一致 |
| T5 `LV_FUNCTION_ESTIMATION` | 强 | 较完整 | 可直接构建（优先 EchoNet-Dynamic） | 一致 |
| T6 `LV_GEOMETRY_MEASUREMENT` | 强 | 待核 | 有条件构建 | 一致 |
| T7 `REGIONAL_WALL_MOTION` | 强 | 部分 | 有条件构建 | 一致 |
| T11 `CLINICAL_VQA` | 强 | 部分 | 有条件构建（训练与评测来源分开） | 一致 |

**结论：七个强证据任务与预期完全一致（7/7），无新增、无遗漏、无降级。**
未纳入本轮目录的中等证据任务：T2 `IMAGE_ADEQUACY`、T8 `MULTIVIEW_EVIDENCE_INTEGRATION`、T9 `STRUCTURED_FINDINGS_GENERATION`、T10 `STUDY_REPORT_GENERATION`。规范中未出现证据强度为"弱"的任务标题。

## 3. 既有历史产物版本信息与处理决策

### 3.1 私有报告清洗版本链（已核验）

| 版本 | 路径 | 位置 | 依据 |
|---|---|---|---|
| 原始（只读） | `privacy/一个病人-一份报告-多个超声视频/patient_report.csv` | 原始权威表（1,922 行 × 48 列） | `analysis/报告清洗版本链.md`、`report_cleaned_v2/版本说明.md` |
| v1 | `.../report_cleaned/`（`patient_report_cleaned.csv` 等） | 递进清理第一版 | `清洗说明.md` |
| v2 | `.../report_cleaned_v2/`（`patient_report_v2.csv`，1,922 行 × 52 列） | v2 基于 v1，递进最新 | `版本说明.md`（含删除统计 3,110 块与核验） |

**决策：** 后续如涉及报告文本（非本轮七个强证据任务的直接主源），以 **v2** 为文本侧最新版本；v1 保留用于回溯，不覆盖、不删除；原始 `patient_report.csv` 只读。三者不得混用。本轮未生成任何新样本，未修改这些文件。

### 3.2 V1 旧规范产物（v0.3.1 时代）

| 对象 | 版本标识 | 本轮决策 |
|---|---|---|
| `V1/heart_echo_qa_v1/` | 按 v0.3.1 规范（旧任务体系）构建的 106,818 行 QA/VQA | **不作为当前正式数据**；任务定义与 v0.4.4 不兼容（含大量规范 §0.2 明确删除的低价值题型）；保留待用户审阅清理候选；未删除 |
| `V1/抽样审阅_按任务.md`、`资产盘点与验收报告.md`、`待医生核对事项.md` | v0.3.1 旧验收/抽样材料 | 历史归档候选；仅在核对旧产物时参考；未删除 |
| `V1/scripts/build_qa_v1.py`、`make_review_samples.py` | 旧构建/抽样脚本 | 不直接作为新任务构建入口；部分数据读取解析逻辑可作为参考（待重新审计） |
| `V1/统一QA_VQA任务定义与标注规范_v0.3.1_补充单图与本地数据源.md` | 旧规范 | 历史参考保留 |
| `V1/心脏超声统一QA_VQA任务定义与标注规范_v0.4.4.md` | 当前规范 | 只读保留（本轮未修改） |

### 3.3 Stage1_Foundation/tasks 旧任务产物（旧 P1/P2 体系）

| 对象 | 内容 | 本轮决策 |
|---|---|---|
| `CUU-Bench/Stage1_Foundation/tasks/切面分类_view_classification/` | 旧"切面分类"任务产物：`Stage1_View_Classification/`（images 下 6 个来源共 128,773 文件、configs、metadata、reports 等；整目录 6.38 GB / 138,882 文件） | **旧任务定义产物，不直接采用**；含派生帧与索引，可能对 T1 有复用价值，但须重新审计（标签映射/划分/绝对路径/源一致性）后再决定；**本轮不删除** |
| `CUU-Bench/Stage1_Foundation/tasks/结构识别与边界框定位_structure_bbox/` | 2 份分析文档（`SegRWMA_解压核对.md`、`第一阶段数据集详细报告.md`） | 事实线索保留；正文结论需回原始文件复核（本轮已复核若干项，见 `task_label_audit.csv`） |

### 3.4 数据源本地版本标识

| 数据源 | 本地版本/文件 | 版本标识状态 |
|---|---|---|
| CAMUS | `CAMUS_public/` 500 患者版本（README/database_split 齐全） | 本地可读；官方版本号未在目录名标出（待核） |
| EV9V | `Images.tar` + `Videos.tar` + `raw/*_labeled.txt`（2026-12-16 下载） | 官方 split 标签在本地；版本号/发布 commit 未标（待核） |
| EchoNet-Dynamic | `EchoNet-Dynamic.zip`（7.04 GB，10,033 成员） | **zip 名无版本号/发布日期**；规范提及的 LargeIndex/SmallIndex 本地未见 → 待核 |
| EchoNet-LVH | `EchoNet-LVH.zip`（73.79 GB，12,005 成员） | 同上，无版本号/说明文件 → 待核 |
| SegRWMA | `extracted/SegmentLevelSegmentation_echo_dataset/` + 原始 zip（34.9 GiB） | 本地解压核对文档已记录 198 患者/1,664 对/二值 label；发布版本未标（待核） |
| EchoVQA | `Stage1_Foundation/EchoVQA/`（train/val/test + category_mapping + image_reconstruction） | README 标注 own/echonet/camus 拆分与 withheld 规则；发布版本号未标（待核） |
| U2-Bench | `Public/U2-Bench/`（3 个 18_1.tsv） | 版本未标；已确认本地路径与历史报告差异（媒体引用宿主 `18_1.tsv` 在根级不存在） |
| 私有数据 | `report_cleaned_v2/`、`study_usable.csv`、`cine_usable.csv`、`report_usable.csv`、`cine_11class.csv` | v2 版本链完整；切面预测文件为算法输出（非专家真值） |

## 4. 可复用产物（经本轮判断，条件性）

| 产物 | 可复用条件 |
|---|---|
| `privacy/.../study_usable.csv`（1,922 行）、`cine_usable.csv`（12,455 行）、`report_usable.csv`（1,922 行） | 作为私有侧索引底座可复用；文本侧用 `patient_report_v2.csv`（v2）；使用前核对列语义与患者键 |
| `privacy/.../scripts/clean_report/`（`clean_report_text.py`、`clean_report_v2.py`） | 报告清洗脚本可复用；其产出 v2 以版本说明为准，不重复转换 |
| `privacy/.../cine_11class.csv` | 仅作**弱标签候选/候选索引**，不得作 T1 专家真值 |
| `CUU-Bench/_tools/manifest.json`、`dataset_explorer/` 等 | 数据下载与登记信息可作为审计线索，使用前回原始文件核对 |
| `CUU-Bench/Stage1_Foundation/tasks/结构识别与边界框定位_structure_bbox/第一阶段数据集详细报告.md` | 作为线索复用；其关键数字本轮已抽核（如 LVH 46,699 行、EV9V 5,138 标签） |
| `CUU-Bench/Stage1_Foundation/tasks/切面分类_view_classification/` | 仅作为旧任务产物"可能可复用"的待审计对象；不直接作为新 T1 数据 |

## 5. 未解决的版本问题（待用户/作者确认）

1. **规范文件名 v0.4.4 vs 正文 v0.4.3**：哪一个为准确版本标识；是否存在另一份正文标题为 v0.4.4 的规范缺失未提供。
2. EchoNet-Dynamic / EchoNet-LVH 本地 zip 的官方发布版本与配套说明（尤其 `LargeIndex/SmallIndex` 字段出处、CalcValue 单位）。
3. CAMUS 本地发布版本号、质量标签粒度、EF/容积定义来源。
4. EV9V 本地标签的发布版本/官方 split 版本。
5. EchoVQA 本地发布版本与各 source 许可/上游归属。
6. SegRWMA 本地解压版本的官方说明与 xlsx 空白语义、2D 子集定义。
7. U2-Bench 心脏子集与 CAMUS 的上游关系确认。
8. 旧 V1 / Stage1 tasks 产物是否归档/删除：属用户决策（本轮只出 `cleanup_candidates.md`，未删除）。

## 6. 本轮未做的版本相关动作

未修改规范原文、未重命名任何规范/数据文件、未删除旧版本、未在 v1/v2 报告间做合并、未把任何历史产物标记为已完成/已核验。
