# CUU-Bench-Tasks 项目总览（初始化阶段）

- 建立日期：2026-12-26
- 当前阶段：**任务工程初始化与资产审计（骨架）** → 已进入并完成 **Stage 1 四任务构建**（T1/T3/T5/T6，见 `docs/stage1_report.md`）；仍非模型训练阶段
- 工程根目录：`D:\超声数据集\CUU-Bench-Tasks`（配置见 `configs/data_roots.yaml`，当前 profile = windows）
- 唯一规范依据：`D:\超声数据集\V1\心脏超声统一QA_VQA任务定义与标注规范_v0.4.4.md`（63,968 字节，sha256=`069a101f5e5ff2a8efcd566ca22dd7cd001732573eb27e6b78dac81c7caadaaf`；**文件名为 v0.4.4，正文标题/修订说明为 v0.4.3**，见 `version_decision.md`）

## 1. 本轮范围与定位

本轮只做：规范核验、资产审计、目录骨架、路径配置、登记与审计表、版本决策、清理候选清单。

本轮**明确不做**：删除历史文件/目录、移动原始数据集、复制原始图像/视频/DICOM、下载新数据集、构建正式 QA/VQA 样本、生成未经核验的标准化标签、启动训练或推理、占用 GPU、修改规范原文、擅自决定未确认的医学标准/标签定义/数据版本。

## 2. 纳入本轮的七个强证据任务

规范 §3 中"证据强度：强"的任务共 7 个，与任务书预期清单一致（无差异）：

| Task ID | 名称 | 证据强度 | 监督完整度 | 当前可用性（规范口径） |
|---|---|---|---|---|
| T1 | `VIEW_CLASSIFICATION` 标准切面识别 | 强 | 较完整 | 可直接构建（完成本地版本核验后启动） |
| T3 | `ANATOMY_GROUNDING` 心脏结构感知与定位 | 强 | 部分 | 有条件构建 |
| T4 | `CARDIAC_PHASE_LOCALIZATION` 心动周期关键相位定位 | 强 | 较完整 | 可直接构建（按原始标签定义） |
| T5 | `LV_FUNCTION_ESTIMATION` 左室整体收缩功能定量估计 | 强 | 较完整 | 可直接构建（优先 EchoNet-Dynamic） |
| T6 | `LV_GEOMETRY_MEASUREMENT` 左室几何结构定量测量 | 强 | 待核 | 有条件构建 |
| T7 | `REGIONAL_WALL_MOTION` 左室节段运动评估 | 强 | 部分 | 有条件构建 |
| T11 | `CLINICAL_VQA` 影像可回答的临床问题理解 | 强 | 部分 | 有条件构建（训练与评测来源分开） |

证据强度为"中"而未纳入本轮目录的任务（规范原文）：T2 `IMAGE_ADEQUACY`、T8 `MULTIVIEW_EVIDENCE_INTEGRATION`、T9 `STRUCTURED_FINDINGS_GENERATION`、T10 `STUDY_REPORT_GENERATION`。它们的单任务评估见规范 §3，对应目录未在本轮创建。

## 3. 目录结构

```text
CUU-Bench-Tasks/
├── configs/
│   └── data_roots.yaml              # 跨平台数据根路径配置（唯一物理路径来源）
├── tasks/
│   ├── T1_VIEW_CLASSIFICATION/
│   │   ├── README.md
│   │   ├── metadata/                # 数据集信息、任务标签映射、数据源说明
│   │   ├── annotations/original_labels/    # 原始数据集标签引用/说明（不复制媒体）
│   │   ├── annotations/normalized_labels/  # 规范化后标签（本轮未生成）
│   │   ├── splits/                  # 数据划分及来源信息（本轮未生成）
│   │   ├── indexes/                 # 样本索引、媒体引用（本轮未生成）
│   │   └── audits/                  # 标签/重复/泄漏/质量审计
│   ├── T3_ANATOMY_GROUNDING/        # 同上 6 个子目录 + README.md
│   ├── T4_CARDIAC_PHASE_LOCALIZATION/
│   ├── T5_LV_FUNCTION_ESTIMATION/
│   ├── T6_LV_GEOMETRY_MEASUREMENT/
│   ├── T7_REGIONAL_WALL_MOTION/
│   └── T11_CLINICAL_VQA/
└── docs/
    ├── project_overview.md          # 本文件
    ├── source_registry.csv          # 数据源登记（23 行）
    ├── task_label_audit.csv         # 七个任务监督审计（7 行）
    ├── version_decision.md          # 规范/历史产物版本决策
    ├── cleanup_candidates.md        # 疑似无关历史产物清单（未删除）
    └── initialization_report.md     # 本轮初始化报告
```

说明：
- 七个任务均采用同一套最小目录职责（metadata / original_labels / normalized_labels / splits / indexes / audits），每个任务有独立 `README.md`（任务卡片含 13 项字段）。目录当前为空骨架，**未生成任何正式索引/标签/划分**，不将骨架写成已完成的数据集。
- 不复制原始图像、视频、DICOM：任务目录未来只保存样本索引、标签文件、划分、数据源映射、审计报告与必要处理配置。
- 原始标签与标准化标签分目录；标准化标签将来由独立映射重新生成，不覆盖原始标签。

## 4. 数据路径配置原则

`configs/data_roots.yaml`：

- 根路径只在配置文件中维护，`active_profile` 区分 `windows`（本机已核验真实路径）与 `linux`（**待配置占位符**，未在 Linux 验证）。
- 本机实际根：
  - `PUBLIC_DATA_ROOT = D:/超声数据集/CUU-Bench`（Stage1–Stage5 公开数据集）
  - `PUBLIC_AUX_DATA_ROOT = D:/超声数据集/Public`（U2-Bench、MIMIC-IV-ECHO 测量表等辅助公开数据）
  - `PRIVATE_DATA_ROOT = D:/超声数据集/privacy`
  - `TASK_PROJECT_ROOT = D:/超声数据集/CUU-Bench-Tasks`
- 约定样本媒体引用为 `<source_id>:<数据源内相对路径>`；样本索引用 `source_id` + `data_root_key` + `local_relpath` 解析，**不保存本机绝对路径**（规范 §8）。
- 未把任何相对路径或占位符伪装成有效路径。

## 5. 资产分类（摘要）

详细登记见 `source_registry.csv`（23 个数据源）与 `initialization_report.md` §2。

- **A. 原始资产（只读保留，不删除）**：`CUU-Bench/Stage1_Foundation`（CAMUS_public、EchoVQA、K02_EchoNet-Dynamic、K03_EchoNet-LVH、K10_EchoXFlow、K16_CardiacNet、N01_RHD、N02_EV9V、N03_SegRWMA）、Stage2–Stage5 各数据集、`Public/`（U2-Bench、mimic-IV-echo-1.0.1、ReXSonoVQA）、`privacy/`（私有临床数据与派生索引）。
- **B. 可复用资产**：私有 `study_usable.csv` / `cine_usable.csv` / `report_usable.csv` 三表、`report_cleaned_v2/`（v2 递进最新）、`cine_11class.csv`（预测候选，非真值）、`scripts/clean_report/`（清洗脚本）、`CUU-Bench/_tools/`（下载清单与工具）、旧分析文档（事实线索，需回原始文件复核）、`V1/` 中规范原文。
- **C. 疑似无关历史产物（仅标记，未删除）**：`V1/heart_echo_qa_v1/`（v0.3.1 旧规范产物）、`V1` 旧报告/脚本、`CUU-Bench/Stage1_Foundation/tasks/` 旧 P1/P2 任务产物（部分可复用性待评估）、`privacy/echoatlas_vqa/`、`privacy/eval_out/`、旧 task0 数据/脚本等，详见 `cleanup_candidates.md`。

## 6. 当前任务监督状态速览

| 任务 | 主数据源 | 本轮核验到的关键事实 | 核心未决问题 |
|---|---|---|---|
| T1 | N02_EV9V | 5,138 标签；Videos.tar 5,138 mp4 与标签 100% 匹配；官方 3,683/567/888 | 9 类映射、抽帧规则、EchoVQA source 许可 |
| T3 | K01_CAMUS / K02 / K03 / N03 | 原生 bbox=0；CAMUS gt {1,2,3}；LVH 卡尺端点非轮廓；SegRWMA 二值掩码 | bbox 派生规则、坐标归一化、轮廓语义 |
| T4 | K02 | FileList 无 ED/ES 帧列；VolumeTracings 含 Frame；规范提到的 LargeIndex/SmallIndex 本地未见 | ED/ES 帧语义、患者键、SegRWMA 相位 |
| T5 | K02 / K01 | FileList 10,030 行 EF/EDV/ESV 全有值；CAMUS cfg 含 EF；私有 EF 为目测弱标签 | 单位/定义、CAMUS EF 定义、患者隔离 |
| T6 | K03 | 46,699 行、12,000 视频、6 种 Calc、卡尺端点；split 行数已读 | 单位、关键点语义、ED/ES 配对、完整性 |
| T7 | N03 | 198 患者×18 段=3,564 节段；45 异常节段；14 阳性患者；2D 文件 1,058 | 4D 抽帧/时相、空白语义、患者级 split |
| T11 | K21 / K09 | EchoVQA 14,299 条、source 分布已核；MIMICEchoQA 本地未获取 | own 许可、患者键、逐条可回答性、DUA |

## 7. 后续阶段（不在本轮执行）

按规范 §8 的分期，仅针对本轮七个强证据任务：

1. 先做规范 Stage 1 中属于强证据且数据最扎实的任务：T1（EV9V）→ T3（CAMUS / EchoNet-Dynamic / EchoNet-LVH）→ T5（EchoNet-Dynamic）→ T6（EchoNet-LVH）。
2. 再做 Stage 2 相关强证据任务：T4（EchoNet-Dynamic）→ T7（SegRWMA 2D 子集）→ T11（EchoVQA 可追溯子集；MIMICEchoQA 外部评测另备）。
3. 任一样本构建前：完成对应 `task_label_audit.csv` 中的未核验项、冻结标签映射与派生规则、按患者级隔离建立 split，并先交付索引/审计供用户确认，再生成正式 JSONL。
4. `IMAGE_ADEQUACY`、`MULTIVIEW_EVIDENCE_INTEGRATION`、`STRUCTURED_FINDINGS_GENERATION`、`STUDY_REPORT_GENERATION` 等非"强"证据任务不在本轮目录/构建范围内。
