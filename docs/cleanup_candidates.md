# 疑似无关历史产物 · 待清理清单（cleanup_candidates）

- 生成日期：2026-12-26
- **本轮未执行任何删除、移动或修改操作。** 本文件仅记录候选与风险，最终是否清理由用户审核后决定。
- 判定依据：v0.4.4 规范的任务体系（七个强证据任务 + 统一粒度 `single_image / single_cine / study_multicine / study_multimodal`）与 §0.2 删除清单；旧产物是否属于 v0.3.1 旧任务体系、是否可被当前任务直接复用。

## 0. 结论摘要

| ID | 路径 | 大小 | 建议 |
|---|---|---|---|
| C1 | `V1/heart_echo_qa_v1/` | 96 MB（7 个 JSONL + 2 个元文件） | 低风险候选：可归档后删除 |
| C2 | `V1/抽样审阅_按任务.md` | 80 KB | 低风险候选：可删除 |
| C3 | `V1/资产盘点与验收报告.md` | 12 KB | 低风险候选：可归档；若要保留历史快照则留 |
| C4 | `V1/待医生核对事项.md` | 4.0 KB | 低风险候选：可归档 |
| C5 | `V1/scripts/`（build_qa_v1.py、make_review_samples.py） | 56 KB | 低风险候选：可归档 |
| C6 | `CUU-Bench/Stage1_Foundation/tasks/切面分类_view_classification/` | 6.38 GB / 138,882 文件 | **暂不删除**：可能可复用，先审计 |
| C7 | `privacy/一个病人-一份报告-多个超声视频/scripts/task0/`（含 data/task0_*.jsonl） | 含于 scripts 2.83 MB | 候选：旧 task0 样本/脚本，可归档 |
| C8 | `privacy/一个病人-一份报告-多个超声视频/echoatlas_vqa/` | 0.07 MB / 7 文件 | 候选：旧 EchoAtlas 分析资料，可归档 |
| C9 | `privacy/eval_out/` + `privacy/qw3vl_lora.txt` + `privacy/训练方案建议.md` | 0.33 MB + 333 KB + 13 KB | 候选：旧模型评测/训练建议，可归档 |
| C10 | `privacy/一个病人-一份报告-多个超声视频/analysis/task0/` | 含于 analysis 0.06 MB | 候选：旧 task0 分析，可归档 |
| C11 | `privacy/一个病人-一份报告-多个超声视频/scripts/echoatlas_vqa/` | 含于 scripts 2.83 MB | 候选：旧 VQA 构建脚本，可归档 |

> 所有 C 类候选均**不包含原始 DICOM / cine / 原始图像本体**；原始数据资产见 `source_registry.csv` 与 `initialization_report.md` §2。

## C1. `V1/heart_echo_qa_v1/`

- **类型**：目录；JSONL 样本 + CSV/JSON 元数据（7 个任务 JSONL：`private/PRIVATE_ECHO_V2/structured_qa.jsonl`、`visual_candidates.jsonl`；`public/K01_CAMUS/single_image_vqa.jsonl`、`study_multicine_vqa.jsonl`；`public/K21_ECHOVQA/existing_single_image_qa_by_source.jsonl`；`public/L01_U2BENCH_HEART/single_image_vqa.jsonl`；`public/N02_EV9V/single_cine_vqa.jsonl`；另有 `source_registry.csv`、`验收统计.json`）。
- **大小**：96 MB；共 106,818 行（`usable_v1` 18,482 / `candidate` 88,336，2026-12-26 V1 验收记录）。
- **当前用途**：按 v0.3.1 旧规范构建的第一版 QA/VQA 数据（A1–A4 结构化 QA、CAMUS 单图/Study QA、EV9V 单 cine、EchoVQA 复用、U2-Bench、私有视觉候选）。
- **与新规范的关联**：**旧任务体系产物**。v0.4.4 §0.2 明确删除"结构化字段复述、显式阈值比较、固定答案无区分度 QA、数据集元信息查询、仅报告原句的伪视觉问答"等；本目录大量样本属于这些类别。且样本内含本机绝对路径（与新规范 §8 "不写绝对路径" 冲突）。
- **复用价值**：低。仅可作为旧版对照/消融基线或解析参考；不能当作 v0.4.4 正式训练数据。
- **建议与理由**：用户确认后可**归档后删除**；不会影响任何原始数据或新工程骨架。若需要保留 v0.3.1 到 v0.4.4 的演进对照，可压缩归档到工程外。
- **删除风险**：失去 v0.3.1 阶段产物与 63 例抽样审阅基线；**不影响原始公开/私有数据**；不可从当前工程再生（需旧脚本重跑），但旧版本本身已被 v0.4.4 取代。
- **清理前置条件**：用户明确确认；建议先整体打包备份。

## C2. `V1/抽样审阅_按任务.md`

- **类型**：Markdown 文档（21 组 × 3 例抽样全文，含路径核验附录）。
- **大小**：80 KB。
- **当前用途**：2026-12-26 为人工审阅 v0.3.1 旧样本而生成的抽样本。
- **与新规范关联**：旧样本的人工审阅材料，无当前任务价值。
- **复用价值**：无（仅追溯旧样本问题）。
- **建议**：可随 C1 一并归档/删除。
- **删除风险**：失去旧版抽样审阅记录；不影响数据。
- **前置条件**：用户确认。

## C3. `V1/资产盘点与验收报告.md`

- **类型**：Markdown（v0.3.1 验收报告：资产盘点、验收标准对照）。
- **大小**：12 KB。
- **当前用途**：旧规范的验收记录与资产盘点快照。
- **与新规范关联**：旧任务验收文档；其中资产事实（数据文件数、路径）部分已在本轮重新核验并写入新报告。
- **复用价值**：中低——作为 2026-12-26 旧快照参考；新工程以 `initialization_report.md` 为准。
- **建议**：可归档或保留为历史快照；如清理需先确认不依赖其数字。
- **删除风险**：失去旧版验收记录；不影响原始数据。
- **前置条件**：用户确认。

## C4. `V1/待医生核对事项.md`

- **类型**：Markdown（v0.3.1 候选规则/核对清单）。
- **大小**：4.0 KB。
- **当前用途**：旧版待医生核对事项。
- **与新规范关联**：旧版候选规则核对表；v0.4.4 下部分核验结论已进入 `task_label_audit.csv`。
- **复用价值**：低。
- **建议**：可归档。
- **删除风险**：失去旧版医生核对清单；不影响原始数据。
- **前置条件**：用户确认。

## C5. `V1/scripts/build_qa_v1.py`、`V1/scripts/make_review_samples.py`

- **类型**：Python 脚本（旧规范构建/抽样脚本，56 KB）。
- **大小**：56 KB。
- **当前用途**：v0.3.1 样本生成与抽样。
- **与新规范关联**：旧任务构建脚本；任务定义已不适用。CAMUS NIfTI 读取等小函数可能有参考价值。
- **复用价值**：低（参考级）。
- **建议**：随 V1 归档；不作为新构建入口。
- **删除风险**：失去旧构建逻辑与可复现旧样本的唯一脚本；不影响原始数据。
- **前置条件**：用户确认。

## C6. `CUU-Bench/Stage1_Foundation/tasks/切面分类_view_classification/`

- **类型**：目录；旧 P1"切面分类"任务产物（`Stage1_View_Classification/`：`images/` 6 个来源 128,773 个图片文件、`configs/config.yaml`、`metadata/`（含 `partial/` 与 `source_audit.json`）、`reports/source_audit.md`、`preprocessing/`、`logs/`、`cache/`；另有 `切面数据分析.md`）。
- **大小**：整目录 6.38 GB / 138,882 文件；`images/` 下：CAMUS 2,000、EV9V 11,216、EchoNet-Dynamic 80,240、EchoNet-LVH 27,637、EchoVQA 8,719、SegRWMA 8,961（合计 128,773 文件）。
- **当前用途**：2026-12-24 按旧任务体系生成的切面分类中间产物（抽帧/索引/分析）。
- **与新规范关联**：**旧任务体系产物**（旧 P1/P2 任务，不是 §2.1 的 `VIEW_CLASSIFICATION` task_id 定义；帧来源/抽帧策略/标签映射均需重新审计）。其中可能包含 T1 可复用的抽帧与标签索引。
- **复用价值**：待评估（可能中）。需核实：抽帧规则是否保留视频归属、是否使用官方 split、标签映射是否符合 v0.4.4 T1、是否含本机绝对路径、是否存在未经验证的标签。
- **建议与理由**：**暂不删除**，先做复用审计；若确认不可复用或与 T1 新索引冲突，再由用户决定归档清理。
- **删除风险**：高——删除后重新从 tar/zip 抽帧与建索引需额外工时与磁盘，且可能丢失当时生成的 `metadata/source_audit.json`、`partial/*.jsonl` 映射（如 EV9V 抽帧计数等）。
- **前置条件**：复用审计结论 + 用户确认。

## C7. `privacy/一个病人-一份报告-多个超声视频/scripts/task0/`

- **类型**：目录；旧 task0 脚本（`audit_signal.py`、`build_task0_data.py`、`task0_mine.py`、`task0_ratio.py`、`task0_verify.py`）+ `data/task0_train.jsonl`、`task0_val.jsonl`、`task0_test.jsonl`、`task0_stats.json`。
- **大小**：含于 `scripts/` 2.83 MB（14 文件）。
- **当前用途**：旧规范下"结构化测量 → 描述"任务的样本与脚本。
- **与新规范关联**：旧任务产物；v0.4.4 中对应能力为 T9 `STRUCTURED_FINDINGS_GENERATION`（中等证据，且不在本轮 7 任务内）。
- **复用价值**：低（仅旧规则/样本参考）。
- **建议**：可归档；如未来做 T9 需先按 v0.4.4 重新审计旧规则。
- **删除风险**：失去旧 task0 样本与规则实现；不影响原始数据与清洗版本链。
- **前置条件**：用户确认。

## C8. `privacy/一个病人-一份报告-多个超声视频/echoatlas_vqa/`

- **类型**：目录；7 个 Markdown/CSV 文档（EchoAtlas 论文核对、诊断类别审核与修订、问题池 `vqa_question_pool.csv` 等）。
- **大小**：0.07 MB。
- **当前用途**：旧阶段对 EchoAtlas VQA 文献/题目的本地可做性分析。
- **与新规范关联**：旧分析资料；不是 v0.4.4 任务样本或标签；与七个强证据任务无直接对应。
- **复用价值**：低-中（背景参考，或未来 T11/T9 讨论参考，不作标签依据）。
- **建议**：可归档为参考文档；不建议作为数据构建输入。
- **删除风险**：失去历史分析文档；不影响数据。
- **前置条件**：用户确认。

## C9. `privacy/eval_out/`、`privacy/qw3vl_lora.txt`、`privacy/训练方案建议.md`

- **类型**：目录 + 文本；旧模型评测产物（`eval_out/`：`build_viz.py`、`qw3vl_lora_前30例对比.html`、`qw3vl_lora_评测报告.md`、`qw3vl_lora_逐条指标.csv`；`qw3vl_lora.txt` 为日志/输出文本；`训练方案建议.md` 为旧建议）。
- **大小**：`eval_out/` 0.33 MB（4 文件）；`qw3vl_lora.txt` 333 KB；`训练方案建议.md` 13 KB。
- **当前用途**：旧模型（qwen3-vl LoRA）的评测与训练建议记录。
- **与新规范关联**：与 v0.4.4 任务工程无直接关系；当前本轮不允许训练/推理。
- **复用价值**：低（历史实验记录）。
- **建议**：可归档；若需保留实验轨迹可保留。
- **删除风险**：失去旧模型评测基线；不影响任何原始数据。
- **前置条件**：用户确认。

## C10. `privacy/一个病人-一份报告-多个超声视频/analysis/task0/`

- **类型**：目录；3 个 Markdown（`task0_测量指标与描述对应关系.md`、`task0_训练方案.md`、`排除指标清单.md`）。
- **大小**：含于 `analysis/` 0.06 MB。
- **当前用途**：旧 task0 分析文档。
- **与新规范关联**：旧任务分析；部分测量字段映射事实可作私有侧参考。
- **复用价值**：低-中（字段语义线索）。
- **建议**：可归档；保留不影响骨架。
- **删除风险**：失去字段映射/旧规则线索；不影响原始数据。
- **前置条件**：用户确认。

## C11. `privacy/一个病人-一份报告-多个超声视频/scripts/echoatlas_vqa/`

- **类型**：目录；`build_vqa.py`（旧 VQA 构建脚本）。
- **大小**：含于 `scripts/` 2.83 MB。
- **当前用途**：旧 EchoAtlas VQA 构建脚本。
- **与新规范关联**：旧任务/旧分析脚本；与 v0.4.4 七个任务无直接关系。
- **复用价值**：低。
- **建议**：可归档。
- **删除风险**：失去旧脚本；不影响数据。
- **前置条件**：用户确认。

## 非清理候选（明确保留，避免误删）

| 对象 | 保留理由 |
|---|---|
| `CUU-Bench/Stage1_Foundation/**` 原始数据集（CAMUS_public、EchoVQA、K02_EchoNet-Dynamic、K03_EchoNet-LVH、K10_EchoXFlow、K16_CardiacNet、N01_RHD、N02_EV9V、N03_SegRWMA）及 Stage2–Stage5 全部数据集目录 | 原始资产（A 类），必须保留 |
| `Public/U2-Bench`、`Public/mimic-IV-echo-1.0.1`、`Public/ReXSonoVQA` 及 `Public/*.md` 审核资料 | 原始资产 / 审核依据 |
| `privacy/` 顶层 CSV/XLSX/MD（`study_usable.csv`、`cine_usable.csv`、`report_usable.csv`、`最终数据.csv`、`.xlsx`、`数据集说明.md`） | 原始/索引资产；`report_usable.csv` 为权威报告测量表，`最终数据.csv` 历史归档 |
| `privacy/.../report_cleaned/`（v1）与 `report_cleaned_v2/`（v2） | 版本链溯源；v2 为最新，v1 保留；不混用 |
| `privacy/.../scripts/clean_report/`（`clean_report_text.py`、`clean_report_v2.py`） | 可复用清洗脚本（B 类） |
| `privacy/.../analysis/报告清洗版本链.md`、`评估指标体系.md`、`阶段一_检查所见任务拆解分析.md` | 版本链/评估口径依据，保留 |
| `CUU-Bench/_tools/`（除缓存外）、`dataset_explorer/`、`*.md` 分析报告 | 下载清单/工具/审核依据（B 类，使用前回原文件核） |
| `CUU-Bench/Stage1_Foundation/tasks/结构识别与边界框定位_structure_bbox/*.md` | 事实线索与解压核对记录（需回原始文件复核） |
| `V1/心脏超声统一QA_VQA任务定义与标注规范_v0.4.4.md`、`V1/统一QA_VQA任务定义与标注规范_v0.3.1_…md` | 当前规范原文（只读）/ 历史规范；不修改、不删除 |
| 各目录下 `.workbuddy/`（历史记忆/日志） | 项目历史记录，保留 |

## 删除前建议流程（用户确认后）

1. 逐项确认 C1–C11 中要清理的条目，并记录确认人/日期。
2. 先整体打包备份到工程外（保留相对路径清单与 SHA-256 清单）。
3. 不在本任务工程目录内直接删除原始数据目录；仅清理已确认的旧任务产物。
4. 清理后回写 `cleanup_log.md`（逐条路径、操作、校验结果），并重新运行骨架核验（目录/文件是否完好）。

> 再次声明：**本轮（2026-12-26）未删除、未移动任何文件。**
