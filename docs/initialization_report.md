# CUU-Bench-Tasks 初始化报告（initialization_report）

- 报告日期：2026-12-26
- 本轮定位：**任务工程初始化与资产审计阶段**（不是数据集正式构建）
- 工程根：`D:\超声数据集\CUU-Bench-Tasks`
- 规范依据：`D:\超声数据集\V1\心脏超声统一QA_VQA任务定义与标注规范_v0.4.4.md`（63,968 字节；sha256 `069a101f5e5ff2a8efcd566ca22dd7cd001732573eb27e6b78dac81c7caadaaf`）
- 声明：本轮未删除、未移动、未复制原始媒体、未下载、未构建正式 QA/VQA 样本、未生成标准化标签、未训练/推理、未修改规范原文。

---

## 1. 规范核验结果

### 1.1 实际读取的规范文件

- 路径：`D:\超声数据集\V1\心脏超声统一QA_VQA任务定义与标注规范_v0.4.4.md`
- 大小：63,968 字节；sha256：`069a101f5e5ff2a8efcd566ca22dd7cd001732573eb27e6b78dac81c7caadaaf`
- 实际完整读取（§0–§10，881 行级别全文）。

### 1.2 版本号核验

| 项 | 结果 |
|---|---|
| 文件名标识 | **v0.4.4** |
| 正文第 1 行标题 | `心脏超声统一 QA / VQA 任务定义与标注规范 v0.4.3` |
| 正文修订说明（第 6–7 行） | 日期 2026-12-26；"v0.4.3 在保留 v0.4.2 任务定义与样本字段的基础上，增加各任务的证据强度、监督完整度和当前可用性评估。" |
| 版本一致性 | **不一致**（文件名 v0.4.4 vs 正文 v0.4.3） |

**处理**：不判断哪个版本正确；不修改规范原文；以该文件实际正文定义为本轮唯一依据；已写入 `docs/version_decision.md` 待用户/规范作者确认。另有历史文件 `V1/统一QA_VQA任务定义与标注规范_v0.3.1_补充单图与本地数据源.md`（旧版，仅历史参考）。

### 1.3 七个强证据任务最终清单与差异

从规范 §3 逐任务"监督可用性评估"提取"证据强度：强"：

| Task ID | 任务目录名 | 证据强度 | 监督完整度 | 当前可用性（规范原文口径） | 与预期 |
|---|---|---|---|---|---|
| T1 | `VIEW_CLASSIFICATION` | 强 | 较完整 | 可直接构建（完成本地版本核验后启动） | 一致 |
| T3 | `ANATOMY_GROUNDING` | 强 | 部分 | 有条件构建 | 一致 |
| T4 | `CARDIAC_PHASE_LOCALIZATION` | 强 | 较完整 | 可直接构建（按原始标签定义） | 一致 |
| T5 | `LV_FUNCTION_ESTIMATION` | 强 | 较完整 | 可直接构建（优先 EchoNet-Dynamic） | 一致 |
| T6 | `LV_GEOMETRY_MEASUREMENT` | 强 | 待核 | 有条件构建 | 一致 |
| T7 | `REGIONAL_WALL_MOTION` | 强 | 部分 | 有条件构建 | 一致 |
| T11 | `CLINICAL_VQA` | 强 | 部分 | 有条件构建（训练与评测来源分开） | 一致 |

**与预期清单差异：无。** 七个全为强证据，无新增/缺失/降级。
**未纳入**（证据强度"中"）：T2 `IMAGE_ADEQUACY`、T8 `MULTIVIEW_EVIDENCE_INTEGRATION`、T9 `STRUCTURED_FINDINGS_GENERATION`、T10 `STUDY_REPORT_GENERATION`。规范正文未出现"证据强度：弱"的任务标题。

---

## 2. 资产审计结果

### 2.1 公开数据访问情况（全部目录已实际列出/读取；无权限不足目录）

| 数据源（逻辑 ID） | 本地位置（相对各自 root） | 状态 | 本轮核验要点 |
|---|---|---|---|
| K01_CAMUS | `PUBLIC/Stage1_Foundation/CAMUS_public` | 可用（已解压） | 500 患者；官方 400/50/50；gt 像素 `{1,2,3}` 实测 |
| K02_ECHONET_DYNAMIC | `.../K02_EchoNet-Dynamic/EchoNet-Dynamic.zip` | 可用（zip 未解压；CSV 可读） | FileList 10,030 行、Split 7,465/1,288/1,277；EF/EDV/ESV 全有值；VolumeTracings 表头已读；**未见 LargeIndex/SmallIndex** |
| K03_ECHONET_LVH | `.../K03_EchoNet-LVH/EchoNet-LVH.zip` | 可用（zip 未解压；CSV 可读） | MeasurementsList 46,699 行 / 12,000 文件 / 6 种 Calc；split 行 40,756/4,579/1,364；卡尺端点字段 |
| N02_EV9V | `.../N02_EV9V`（Images.tar、Videos.tar、raw/） | 可用（tar 未解包） | 标签 5,138（3,683/567/888）；Videos.tar 5,138 mp4 与标签 100% 匹配（本轮复核） |
| N03_SEGRWMA | `.../N03_SegRWMA/extracted/` + 原 zip | 可用（已解压） | 198 患者；3,564 节段；**45 异常节段、14 阳性患者**；2D 文件 1,058；label 二值 `{0,1}`；1,664 对 |
| K21_ECHOVQA | `.../EchoVQA` | 可用 | 14,299 条；74,788 回复；source = own 11,473 / echonet 2,610 / camus 216；14,348 条样例图像路径不存在且已标注 withheld |
| K10_ECHOFLOW | `.../K10_EchoXFlow` | 可用（本轮未展开） | 673 文件 / 约 447 GB；许可文件存在 |
| K16_CARDIACNET | `.../K16_CardiacNet/abnormcardiacechovideos.zip` | 可用（未解压） | 9.74 GB |
| N01_RHD | `.../N01_RHD` | 部分可用（未全量） | imaging/Philips_Lumify + tabular；CC0 1.0 |
| N05_SR-TEE | `Stage2_Advanced/N05_SR-TEE/SRTEE.zip` | 部分可用（分片未齐，历史记录 9/186） | 100 MB |
| N12_ZZU-ZUA | `Stage2_Advanced/N12_ZZU-ZUA/ZZU-ZUA.zip` | 可用（未解压） | 3.99 GB |
| N06_HEARTCYCLE / N07_FETALPW / N08_FOCUS / N09_DELTA | `Stage3_Evidence/…` | 可用（raw 目录 / zip） | 仅目录级清点 |
| K15_ECHOCARDIO_FMC718 | `Stage4_Clinical/…` | 可用（2 CSV） | 仅目录级清点 |
| D02_ECHOFLOW / G01_SONOINSTRUCT | `Stage5_Reporting/…` | 可用（zip/parquet） | 仅目录级清点 |
| L01_U2BENCH_HEART | `PUBLIC_AUX/U2-Bench` | 可用 | 3 个 `18_1.tsv` 各 102 行，列含 `gt_bbox` 等；历史统计 102 唯一图/17 patient_id；媒体引用宿主根级 `18_1.tsv` 不存在 |
| K08_MIMIC_IV_ECHO | `PUBLIC_AUX/mimic-IV-echo-1.0.1/structured-measurement.csv` | 部分可用（仅测量表，无影像；2.64 GB） | 表头已读；行数/完整性/许可待核 |
| L02_REXSONOVQA | `PUBLIC_AUX/ReXSonoVQA` | 可用 | 仅 1 条心脏相关（历史记录） |
| K09_MIMICECHOQA | 本地不存在 | **未获取** | 评测候选，需 PhysioNet DUA |

> 注：本表缩写 `PUBLIC` = `PUBLIC_DATA_ROOT`（`D:/超声数据集/CUU-Bench`），`PUBLIC_AUX` = `PUBLIC_AUX_DATA_ROOT`（`D:/超声数据集/Public`）。完整 23 行登记与许可/划分/notes 见 `docs/source_registry.csv`。

### 2.2 私有数据访问情况

路径：`D:\超声数据集\privacy`（`PRIVATE_DATA_ROOT`）。

| 资产 | 大小/行数 | 状态与备注 |
|---|---|---|
| `一个病人-一份报告-多个超声视频/patient_report.csv` | 原始只读表（1,922×48 级） | 可读（UTF-8 BOM）；只读不改 |
| `report_cleaned_v2/patient_report_v2.csv` | 1,922 行 × 52 列（1.55 MB） | 可读；**v2 为版本链最新** |
| `study_usable.csv` / `cine_usable.csv` / `report_usable.csv` | 1,922 / 12,455 / 1,922 行 | 可读；三表为患者/检查/cine 索引；隐私数据，不外传 |
| `一个病人-一份报告-多个超声视频/cine_11class.csv` | 12,455 行 × 31 列 | 可读；含切面类别/置信度/EchoONE支持（**预测值，非专家真值**） |
| `一个病人-一份报告-多个超声视频/report_cleaned/`（v1）、`report_cleaned_v2/`（v2） | 6 文件 / 6 文件 | v1→v2 递进；v2 删除 3,110 块；版本链已核 |
| 私有 DICOM / cine 影像 | — | **不在可读/查看范围**（按规范数据边界）；本轮未触碰 |
| `privary` 顶层 `最终数据.csv`（1.08 MB，GBK 编码）、xlsx 等 | — | 原始归档/上游表；只读不修改 |

### 2.3 历史产物分类

- **A 类（原始资产，必须保留）**：`CUU-Bench/Stage1_Foundation` 全部原始数据集及 Stage2–5；`Public/` 原始数据集与审核文档；`privacy/` 原始表/影像目录与版本链原表。
- **B 类（可复用资产）**：私有 `study_usable.csv` / `cine_usable.csv` / `report_usable.csv` 三表；`report_cleaned_v2/`（文本侧最新）；`scripts/clean_report/` 清洗脚本；`CUU-Bench/_tools/` 下载清单/工具（`manifest.json` 等）；`Stage1_Foundation/tasks/结构识别与边界框定位_structure_bbox/*.md` 与 `CUU-Bench/数据集支持分析` 等分析文档（**仅作线索，需回原始文件复核**）；`V1/` 中规范原文（只读）。
- **C 类（疑似无关历史产物，仅标记未删除）**：
  - `V1/heart_echo_qa_v1/`（v0.3.1 旧规范产物，96 MB，106,818 行）及旧抽样/验收报告、旧构建脚本；
  - `CUU-Bench/Stage1_Foundation/tasks/切面分类_view_classification/`（旧 P1 任务产物，6.38 GB / 138,882 文件；**暂不删除，先评估复用**）；
  - `privacy/.../scripts/task0/`（旧 task0 样本/脚本）、`privacy/.../echoatlas_vqa/`（旧分析）、`privacy/eval_out/` + `qw3vl_lora.txt` + `训练方案建议.md`（旧模型评测/建议）、`privacy/.../analysis/task0/`、`privacy/.../scripts/echoatlas_vqa/`。
  - 详见 `docs/cleanup_candidates.md`（含每项路径/类型/大小/用途/复用价值/风险；本轮未执行删除）。

### 2.4 可复用资产（条件性）

见 `docs/version_decision.md` §4。要点：可复用限定为**索引/清洗脚本/线索文档**，不是当前正式标签；任何历史分析结论（如旧报告中的计数）本轮抽核一致但未逐条复核；旧 `V1` 的 QA 样本**不可直接复用**为 v0.4.4 任务样本。

### 2.5 无法核验 / 未核验的资产

- **K09_MIMICEchoQA**：本地不存在；PhysioNet 受控，未获取，不能当作可用资产。
- **压缩包内部**（K02/K03 的视频；N02 的 Images.tar/Videos.tar；K16/N05/N12/N06–N09/D02/G01 的压缩内容）：仅核对了成员清单/CSV 或目录，视频帧内容未逐帧核验，属后续阶段。
- **K03 EchoNet-LVH / K02 EchoNet-Dynamic**：CSV 已读但未解压；单位、关键点语义、患者键、帧索引对应关系**待核**。
- **私有原始 DICOM/cine**：按规范 Harness 不可查看；未核验影像内容。
- **K08 MIMIC-IV-ECHO**：只读了表头；2.64 GB 行数、完整性、DUA 待核。
- **旧任务产物复用性**（`Stage1_Foundation/tasks/切面分类...`、`V1`）：本轮只登记为待审计；未逐文件审计其标签映射/泄漏风险。
- 目录权限：无不可访问目录；`N05_SR-TEE` 为**分片未齐的部分下载**（不是空目录）。

---

## 3. 工程结构

### 3.1 实际创建位置

`D:\超声数据集\CUU-Bench-Tasks`（与原始公开/私有数据完全分离；创建前目标不存在，无覆盖冲突）。原始数据目录未移动。

### 3.2 完整目录树（本轮创建后实测）

```text
D:\超声数据集\CUU-Bench-Tasks\
├── configs\
│   └── data_roots.yaml
├── docs\
│   ├── project_overview.md
│   ├── source_registry.csv
│   ├── task_label_audit.csv
│   ├── version_decision.md
│   ├── cleanup_candidates.md
│   └── initialization_report.md
└── tasks\
    ├── T1_VIEW_CLASSIFICATION\
    │   ├── README.md
    │   ├── metadata\
    │   ├── annotations\original_labels\
    │   ├── annotations\normalized_labels\
    │   ├── splits\
    │   ├── indexes\
    │   └── audits\
    ├── T3_ANATOMY_GROUNDING\            （同上 6 个子目录 + README.md）
    ├── T4_CARDIAC_PHASE_LOCALIZATION\   （同上）
    ├── T5_LV_FUNCTION_ESTIMATION\       （同上）
    ├── T6_LV_GEOMETRY_MEASUREMENT\      （同上）
    ├── T7_REGIONAL_WALL_MOTION\         （同上）
    └── T11_CLINICAL_VQA\                （同上）
```

- 每个任务均有独立 `README.md`（13 项任务卡片内容，见 §3.3）。
- 任务目录当前为**空骨架**（除 README 外无正式索引/标签/划分）；不存在复制来的媒体文件。

### 3.3 工程化文件清单

| 路径 | 作用 |
|---|---|
| `configs/data_roots.yaml` | 跨平台配置：windows 真实路径 + linux 待配置占位符；`path_policy` 规定样本不存绝对路径、媒体引用格式 `<source_id>:<相对路径>` |
| `docs/project_overview.md` | 项目总览、七个任务、目录、原则、后续阶段 |
| `docs/source_registry.csv` | 23 个数据源登记（14 列：ID/名称/版本/上游/重叠/访问状态/root/相对路径/任务/标签来源/官方划分/许可/核验状态/notes） |
| `docs/task_label_audit.csv` | 7 个任务监督审计（12 列：任务/监督信号/证据强度/完整度/可用性/数据源/标签来源/官方划分/核验状态/主要问题/后续条件） |
| `docs/version_decision.md` | 规范版本不一致、历史产物版本链与决策、待解版本问题 |
| `docs/cleanup_candidates.md` | 11 组清理候选（仅标记，未删除）+ 非候选保留清单 |
| `docs/initialization_report.md` | 本报告 |

---

## 4. 任务监督可用性（逐任务）

### T1 · `VIEW_CLASSIFICATION` 标准切面识别
- 监督信号：视频级/图像级标准切面类别（单图、多图逐图、单 cine）；规范要求标准化类别代码 + 中文名称。
- 数据源：`N02_EV9V`（主）；`K21_ECHOVQA`（辅助候选）；`K01_CAMUS`（2CH/4CH 补充）；`PRIVATE_ECHO`（弱标签候选）。
- 核验结果：EV9V 5,138 标签（train 3,683 / val 567 / test 888），`Videos.tar` 5,138 mp4 与标签 100% 匹配；EchoVQA 14,299 条、source 分布复核；CAMUS 500 患者、split 400/50/50。
- 未解决问题：9 类映射未建；抽帧后帧级索引未建；EV9V 患者键不可重建；EchoVQA own 来源/许可；私有切面预测准确率未核（不得当真值）。
- 后续构建条件：固定 9 类映射 → 按官方 split 抽帧并建索引（同视频帧不跨 split）→ EchoVQA 许可/去重核验 → 分别评估；不得用分类器预测作金标准。

### T3 · `ANATOMY_GROUNDING` 心脏结构感知与定位
- 监督信号：结构类别 + 归一化 bbox；由专家 mask/轮廓/卡尺线派生（E4，要保留派生过程）。
- 数据源：`K01_CAMUS`（主）；`K02_ECHONET_DYNAMIC`；`K03_ECHONET_LVH`；`N03_SEGRWMA`；`L01_U2BENCH_HEART`（候选）。
- 核验结果：原生 bbox=0；CAMUS gt `{1,2,3}`、2,000 ED/ES 单帧；EchoNet-Dynamic VolumeTracings 表头已读；LVH 46,699 行/12,000 文件/6 Calc + 卡尺端点；SegRWMA 1,664 对、二值掩码（非逐节段框）；U2-Bench 三表各 102 行含 `gt_bbox`。
- 未解决问题：bbox 派生规则与坐标归一化未定；EchoNet 轮廓语义未核；LVH 卡尺线非结构轮廓、单位未核；SegRWMA 二值掩码语义未核；U2-Bench 来源不明/媒体路径问题。
- 后续构建条件：固定并记录派生规则 → 先做 CAMUS / EchoNet-Dynamic 首发 → 逐源核坐标/语义/患者划分 → 不补标未提供结构、不把未标注当阴性。

### T4 · `CARDIAC_PHASE_LOCALIZATION` 心动周期关键相位定位
- 监督信号：ED/ES 关键帧索引（帧级监督）。
- 数据源：`K02_ECHONET_DYNAMIC`（主）；`N03_SEGRWMA`（补充候选）。
- 核验结果：FileList 10,030 行有 Split 无 ED/ES 帧索引列；VolumeTracings 含 `Frame`；规范提到的 **LargeIndex/SmallIndex 本地未见**；SegRWMA xlsx 无相位索引列。
- 未解决问题：ED/ES 与 `Frame` 的对应语义/顺序；LargeIndex/SmallIndex 的本地出处；SegRWMA 相位标注；患者键；帧号偏移。
- 后续构建条件：解压 EchoNet-Dynamic → 核实 ED/ES 定义（或找 LargeIndex/SmallIndex）→ 建帧索引与容许窗口评估；**不得将 CAMUS 静态 ED/ES 图用于本任务**。

### T5 · `LV_FUNCTION_ESTIMATION` 左室整体收缩功能定量估计
- 监督信号：cine 级 EF/EDV/ESV 连续数值（E2 临床工作流测量，技师+三级审核）。
- 数据源：`K02_ECHONET_DYNAMIC`（主）；`K01_CAMUS`（补充待核）；`PRIVATE_ECHO`（目测弱标签，分离）。
- 核验结果：FileList 10,030 行 EF/EDV/ESV 全有值（EF 6.907–96.967；EDV 12.619–695.036；ESV 4.351–612.490）；CAMUS cfg 含 EF 字段；私有 v2 1,922 行含 EF 列。
- 未解决问题：EchoNet 单位/定义；CAMUS EF 定义/来源/是否按视图；患者键；私有 EF 目测可靠性。
- 后续构建条件：按官方 split 建 EchoNet 最小回归 → 核单位与标签定义 → CAMUS 定义核清后单独报告 → 私有弱标签分离；不把区间阈值写进问题做简单比较。

### T6 · `LV_GEOMETRY_MEASUREMENT` 左室几何结构定量测量
- 监督信号：PLAX 的 IVS/LVID/LVPW 数值 +（条件性）关键点/线段 + 帧索引。
- 数据源：`K03_ECHONET_LVH`（单一）。
- 核验结果：46,699 行、12,000 唯一文件；Calc 6 种（IVSd 11,756 / LVPWd 11,746 / LVIDd 11,807 / LVIDs 11,312 / LVPWs 46 / IVSs 32）；split 行 40,756/4,579/1,364；每视频测量行 1–11 条（3–4 行为主，287 视频仅 1 条）；`X1,X2,Y1,Y2` 为测量卡尺线端点。
- 未解决问题：单位/缩放；关键点/线段语义与 ED/ES 配对；`Frame` 与视频帧序；患者键；未解压。
- 后续构建条件：解压并核单位/时相 → 先做"视频/帧 → 数值回归"最小任务；监督完整度保持"待核"；不把卡尺线当轮廓真值；不把厚度阈值转成 LVH 诊断。

### T7 · `REGIONAL_WALL_MOTION` 左室节段运动评估
- 监督信号：节段级运动异常标签（6 壁 × 3 段 = 18 节段，1=异常）；`*_label.nii.gz` 二值掩码。
- 数据源：`N03_SEGRWMA`（先限 2D B-mode 子集）。
- 核验结果：**本轮直接读 xlsx 实测**：198 患者 × 18 段 = 3,564 节段；异常 45 个节段；阳性患者 14；2D 相关文件 1,058；label `{0,1}`；1,664 对 nii.gz；分布与规范"45/3564"一致。
- 未解决问题：xlsx 空白/None 语义；4D 抽帧与相位；2D 子集覆盖与患者数；患者级 split 未建；文件名噪声。
- 后续构建条件：确认空白=正常口径 → 筛 2D 子集与患者计数 → 患者级划分 → 报告类别不平衡；不重复采样充数；MCE/LVO 不纳入；不得把节段轮廓当完整运动轨迹。

### T11 · `CLINICAL_VQA` 影像可回答的临床问题理解
- 监督信号：图像/视频可回答的临床封闭式或短文本 QA。
- 数据源：`K21_ECHOVQA`（训练候选）；`K09_MIMICEchoQA`（外部评测候选，本地未获取）。
- 核验结果：EchoVQA 14,299 条、74,788 回复、source 分布（own 11,473 / echonet 2,610 / camus 216）；14,348 条样例图像路径不存在且已标 withheld；MIMICEchoQA 本地不存在。
- 未解决问题：own 上游/许可；衍生图像 withheld 还原；患者键；QA 逐条可回答性；MIMICEchoQA DUA/标签。
- 后续构建条件：按 source 拆分并隔离 own → 仅保留来源可追溯、许可明确、可回答 QA → 训练/评测来源分离 → 不接受报告伪标签；MIMICEchoQA 另行走 PhysioNet 授权。

> 上表为速览；字段化版本见 `docs/task_label_audit.csv`（`evidence_strength` / `supervision_completeness` / `current_usability` / `verification_status` / `known_issues` / `next_steps`）。

---

## 5. 清理候选（本轮未执行任何删除）

完整清单与逐项风险见 `docs/cleanup_candidates.md`。摘要：

- **可考虑清理（低风险，用户确认后）**：`V1/heart_echo_qa_v1/`（旧 v0.3.1 数据 96 MB / 106,818 行）、`V1/抽样审阅_按任务.md`、`V1/资产盘点与验收报告.md`、`V1/待医生核对事项.md`、`V1/scripts/` 旧脚本；`privacy/.../scripts/task0/`、`privacy/.../analysis/task0/`、`privacy/.../echoatlas_vqa/`、`privacy/.../scripts/echoatlas_vqa/`、`privacy/eval_out/` + `qw3vl_lora.txt` + `训练方案建议.md`。
- **暂不建议删除（先审计复用）**：`CUU-Bench/Stage1_Foundation/tasks/切面分类_view_classification/`（6.38 GB / 138,882 文件）及其 `images/`（128,773 图片），删除后重新抽帧/重建索引成本高且可能丢失历史映射；先做复用审计。
- **误删风险提示**：① `V1/heart_echo_qa_v1/` 不含原始媒体，删除不影响原始数据；② 清理前建议整体打包备份并记录 SHA-256；③ `report_cleaned/`（v1）、`report_cleaned_v2/`（v2）、原始三张索引表、原始规范与 RHD/EchoNet 等原始数据**明确保留**。
- 本轮**没有执行删除**；待用户审核清单后另行决定。

---

## 6. 最终状态

### 6.1 已完成（本轮实测存在）

- 规范完整读取 + 版本不一致核验；强证据任务清单与预期 7/7 一致，无差异。
- 资产审计（公开/私有/历史产物/可复用/不可核验）完成：23 个数据源登记；7 个任务监督审计；关键数字实测复核（EV9V 5,138/匹配、EchoNet FileList 10,030、LVH 46,699/12,000、SegRWMA 198/3,564/45/14、EchoVQA 14,299/source、CAMUS 500/400-50-50、私有 1,922/12,455/v2 1,922×52、MIMIC 表头）。
- 工程骨架创建：`CUU-Bench-Tasks/`（configs、docs、7×任务 6 子目录 + README）。
- 基础文件：`configs/data_roots.yaml`（windows 真实 / linux 占位）、`docs/project_overview.md`、`docs/source_registry.csv`、`docs/task_label_audit.csv`、`docs/version_decision.md`、`docs/cleanup_candidates.md`、`docs/initialization_report.md`。
- 未修改/移动/删除任何原始数据或历史文件；未复制媒体；未训练/推理；未下载。

### 6.2 未完成（按计划属后续阶段）

- 七个任务的正式样本索引、标签映射、标准化标签、患者级 split、质量审计报告（规范 §8 Stage 1–2），本骨架故意未生成。
- EchoNet-Dynamic/EchoNet-LVH 解压与逐帧核验；24 类（9 类 EV9V 等）映射表；bbox 派生规则与坐标定义；EchoNet ED/ES 帧索引语义；LVH 单位/关键点；SegRWMA 2D 子集/时相；EchoVQA source 许可/患者键。
- K09 MIMICEchoQA 获取/DUA（未尝试下载，本轮禁止下载）。

### 6.3 被阻塞

- 无"因目录不可访问"的阻塞（全部目录可读；无权限错误）。
- 形式上的阻塞/待核：EchoNet 的 `LargeIndex/SmallIndex` 本地未见；`K09_MIMICEchoQA` 本地缺失且需受控授权；U2-Bench 媒体引用路径（根级 `18_1.tsv`）实际在子目录；私有原始 DICOM/cine 按数据边界不可查看。

### 6.4 待用户确认

1. 规范版本标识：文件名 v0.4.4 vs 正文 v0.4.3 以哪个为准（是否另有 v0.4.4 正文）。
2. `cleanup_candidates.md` 中哪些候选可归档/删除（尤其 `V1/heart_echo_qa_v1/` 与旧 `tasks/切面分类` 的处置）。
3. 是否允许进入下一阶段（Stage 1：T1/T3/T5/T6）构建索引/划分后再生成正式样本。
4. EchoNet 两库解压（需磁盘空间；zip 7.04 GB / 73.79 GB）与是否安装/接受其研究协议条款（数据已在本地，解压前仍需用户确认空间/策略）。
5. CAMUS/EchoVQA 的许可条款是否确认可接受。

### 6.5 下一阶段建议

按规范 §8 且只覆盖本轮七个强证据任务：

1. 先做 T1（EV9V，官方 split 已具备、核验最扎实）：固定 9 类映射 + 抽帧规则 → 建 `indexes/` + `splits/` 草稿；
2. 并行准备 T3（CAMUS 首发，官方 split 已有）与 T5/T6（需先解压 EchoNet 两库并核单位/标签语义）；
3. 再做 T4（依赖 EchoNet 帧索引核验）、T7（SegRWMA 2D 子集 + 患者级 split）、T11（EchoVQA source/许可拆分；MIMICEchoQA 另申请）；
4. 每个任务在正式出样本前提交：标签映射表 + 派生规则 + 患者级 split + 审计结果，供用户确认后冻结。

---

### 附：本轮未触碰/未改变的对象（自检声明）

- 原始数据：`CUU-Bench/**`、`Public/**`、`privacy/**` 下所有原始数据集与 CSV/XLSX 未修改、未移动、未复制媒体。
- 历史产物：`V1/**`、`Stage1_Foundation/tasks/**`、`privacy` 下旧脚本/分析/评测文件未删除、未修改。
- 规范原文：`V1/心脏超声统一QA_VQA任务定义与标注规范_v0.4.4.md` 未被修改（sha256 见 §1.1）。
- 新工程只新增 `CUU-Bench-Tasks/` 下的目录与文件；没有向任何已有目录写入。
