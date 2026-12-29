# T11. CLINICAL_VQA —— 影像可回答的临床问题理解

> 规范依据：`D:\超声数据集\V1\心脏超声统一QA_VQA任务定义与标注规范_v0.4.4.md`（文件名 v0.4.4；正文标题 v0.4.3，版本不一致见 `../../docs/version_decision.md`）。
> 本文件状态：任务工程骨架（2026-12-26），**尚未构建正式样本/索引/划分**。

## 1. Task ID 和名称

- Task ID：`CLINICAL_VQA`
- 名称：影像可回答的临床问题理解
- 优先级：P1（受控；监督可用性为强）

## 2. 任务目标

对临床相关、且由给定图像/视频本身足以回答的问题进行理解。它是补充任务，不应成为简单测量值 QA 的收容区。

## 3. 输入形式

- 单 Cine / Study（多视图）。
- 可保留的问题类型（规范）：
  - 指定结构在当前视图中是否充分显示；
  - 当前视频是否提供评估某项结构/功能所需的视角或动态信息；
  - 给定 cine 中可观察到的、具有明确标签支持的动态异常；
  - 基于同一 Study 多视图输入进行临床相关的封闭式判断。

## 4. 输出形式

- 封闭式或短文本临床答案。

## 5. 规范定义的监督信号

- EchoVQA 的 QA 经专家审核，可作为训练候选；但须来源可追溯、许可明确、与原始数据去重且输入确实可回答。
- MIMICEchoQA（MIMIC-IV-ECHO 与 MIMIC-IV-Note 的衍生评测集）：视频 QA 经两名心脏专科医生审核，**只作为独立评测/外部验证候选，不并入训练**；不把它当作独立新患者来源。
- 每条 QA 必须满足五项条件：问题与输入视图/结构兼容；影像本身提供足够证据；答案有专家标签或可追溯证据；不能只凭报告文本回答；不涉及当前输入中缺失的多普勒信息。
- 不接受"报告说有某病，因此问该视频是否有该病"的自动伪标签。

## 6. 证据强度

**强**（规范 T11 监督可用性评估）。

## 7. 监督完整度

**部分**（QA 覆盖的视图、问题类型和临床目标有限，且 EchoVQA 混合多个来源）。

## 8. 关联数据源

| 数据源 | 逻辑数据源 ID | 角色 |
|---|---|---|
| EchoVQA 超声心动图视觉问答数据集 | `K21_ECHOVQA` | 训练候选（须按 source 拆分、去重、许可核验） |
| MIMICEchoQA（MIMIC-IV-ECHO/Note 衍生评测集） | `K09_MIMICEchoQA` | 独立外部评测候选（本地未获取） |

## 9. 当前可用性

**有条件构建（训练与评测来源分开）**（规范原文口径）。

## 10. 已核验事项

- EchoVQA 本地 14,299 条目（train/val/test JSON）、74,788 个 gpt 回复；`source` 分布：own 11,473 / echonet 2,610 / camus 216（2026-12-26 复核）。
- EchoVQA 含 `category_mapping.json`、`multi_turn_bank.json`、`image_reconstruction.csv`；README 说明 `echonet`/`camus` 来源图像未随仓库（withheld），需按 `image_reconstruction.csv` 还原。
- 本地 EchoVQA 样本中 14,348 条样例引用的图像路径在当前磁盘不存在（对应 withheld 来源，notes 已标注）；`own` 60,440 条路径存在（V1 阶段核验记录）。
- MIMICEchoQA：**本地未获取**（`D:\超声数据集\Public` 与 `CUU-Bench` 阶梯目录均未见其文件；`Public/mimic-IV-echo-1.0.1/` 仅为 MIMIC-IV-ECHO 的 structured-measurement.csv，不是 MIMICEchoQA）。

## 11. 尚未核验事项

- EchoVQA `source=own` 帧的上游采集来源与许可（规范要求隔离，未核清前不并入正式训练）。
- EchoVQA 每条 QA 的专家审核信息、图像粒度、答案字段结构及逐条可回答性。
- EchoVQA 患者级标识/患者级划分依据（JSON 是否有患者键未核验）。
- 与 K01_CAMUS / K02_ECHONET_DYNAMIC 衍生数据的去重规则与还原流程。
- MIMICEchoQA 的可访问性、PhysioNet DUA/许可、测试标签与评测协议（本地缺失，未核验）。
- 规范 §9 第 3 项（EchoVQA source、图像粒度、答案字段与许可）尚未完成。

## 12. 后续数据构建注意事项

- 按 `source` 拆分；`own` 未核清来源/许可前隔离；EchoVQA 衍生自 CAMUS/EchoNet 的部分不得重复计为独立患者来源。
- 训练集仅用来源可追溯、许可明确、与原始数据去重且输入可回答的 QA；MIMICEchoQA 只作独立评测/外部验证，不并入训练。
- 必须逐条满足上述五项 QA 条件；拒绝报告文本派生的视觉 QA 伪标签；不涉及缺失的多普勒信息。
- 不得把 EchoVQA 变成简单测量值 QA 收容区；按患者级/Study 隔离防泄漏。

## 13. 对应规范文档章节

- §0.2 明确删除的低价值任务（伪视觉问答、未提供模态诊断）
- §2.1 核心任务总表（`CLINICAL_VQA`）
- §3 T11 `CLINICAL_VQA`（含监督可用性评估与每条 QA 必须满足的条件）
- §4.1 公开数据集（EchoVQA / MIMICEchoQA 行）
- §4.3 暂不纳入核心训练的资源（`K21_ECHOVQA` 的 own 部分、`K09_MIMICECHOQA`）
- §6.2 证据等级、§6.3 来源谱系与去重
- §8 Stage 2
- §9 第 3 项待核事项
