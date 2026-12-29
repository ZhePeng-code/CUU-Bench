# T3. ANATOMY_GROUNDING —— 心脏结构感知与定位

> 规范依据：`D:\超声数据集\V1\心脏超声统一QA_VQA任务定义与标注规范_v0.4.4.md`（文件名 v0.4.4；正文标题 v0.4.3，版本不一致见 `../../docs/version_decision.md`）。
> 本文件状态：**Stage 1 已构建 CAMUS + EchoNet-Dynamic 子集（26,023 条）**；EchoNet-LVH / SegRWMA / U2-Bench 未纳入；下文区分"已核验"与"尚未核验"。

## Stage 1 构建结果（2026-12-26）

- 任务 JSONL：`indexes/anatomy_grounding.jsonl` — **26,023** 条：CAMUS **6,000**（2,000 ED/ES 单帧 × 3 类：LV_cavity / Myocardium / LA，split 4,800 / 600 / 600）+ EchoNet-Dynamic **20,023**（split train 14,902 / val 2,571 / test 2,550）。
- 输入：CAMUS `K01_CAMUS:database_nifti/<patient>/<patient>_<view>_<phase>.nii.gz`；EchoNet-Dynamic `K02_ECHONET_DYNAMIC:EchoNet-Dynamic.zip::EchoNet-Dynamic/Videos/<FileName>.avi` + `frame_index`。
- 目标：`{"objects":[{"class":"<class>","bbox":[x_min,y_min,x_max,y_max]}]}`（归一化 [0,1]）。
- 派生规则：`metadata/bbox_derivation_rules.md`（CAMUS mask 像素 +1 边界；EchoNet-Dynamic 描记端点极值不加 +1）；映射：`annotations/normalized_labels/structure_label_mapping.csv`。
- 审计：`audits/quality_audit.md`；CAMUS 2,000 帧全部含 1/2/3；EchoNet-Dynamic 原始 20,048 帧（在 FileList 的描记）→ 排除越界 25 帧 → 20,023；另排除 1 个不在 FileList 的视频（2 帧）。
- 未纳入：EchoNet-LVH（卡尺线端点非结构轮廓，不伪造 bbox）；SegRWMA（二值掩码语义待核）；U2-Bench（candidate，来源/许可未确认）。
- 未核验：EchoNet-Dynamic 轮廓身份仅按规范 §3 T3 + 官方数据页；其 Frame→ED/ES 语义留 T4；EchoNet split 无患者键（官方 split 为准）。

## 1. Task ID 和名称

- Task ID：`ANATOMY_GROUNDING`
- 名称：心脏结构感知与定位
- 优先级：P0

## 2. 任务目标

在超声图像中识别指定结构，并定位其空间范围。该任务应检验模型是否真正知道结构在哪里，而不是仅凭问题文本复述结构名称。

## 3. 输入形式

- 单张超声图像（规范主要粒度 `single_image`），含指定目标结构的定位要求。
- 规范示例问题：`请定位图像中的左心室腔，并返回其边界框。` / `图像中左心室心内膜所围成的区域位于哪里？`

## 4. 输出形式

- 结构类别 + 归一化 bbox（`x_min,y_min,x_max,y_max`）+ 可选可见性状态。
- 首版**不要求像素级分割 mask**；如源数据只有 mask/轮廓/轮廓点，可从专家 mask 派生 bbox。
- 具体 bbox 派生规则统一写入对应数据集的处理说明（本任务 `metadata/`），不在每条样本中重复记录。

## 5. 规范定义的监督信号

- 由专家分割轮廓/掩码派生的结构 bbox（属 E4，需保留派生过程）：
  - CAMUS：LV endocardium、LV epicardium、LA 的专家轮廓；
  - EchoNet-Dynamic：LV 轮廓；
  - EchoNet-LVH：PLAX 的 IVS/LVID/LVPW 测量关键点；
  - SegRWMA：左室节段轮廓，先限定 2D 模式。
- 仅标注数据集实际提供的结构；没有标签的瓣膜、主动脉、右心结构不得靠常识补标，也不得把未标注结构当作阴性。
- U2-Bench 心脏子集：仅作为候选，须在本地文件、许可、标签语义核验后使用。

## 6. 证据强度

**强**（规范 T3 监督可用性评估）。

## 7. 监督完整度

**部分**。规范口径：监督集中在左室腔/心肌相关轮廓、左房及节段区域，并非完整心脏解剖结构标注；不同数据集的视图、时相和结构定义并不一致。

## 8. 关联数据源

| 数据源 | 逻辑数据源 ID | 角色 |
|---|---|---|
| CAMUS 心脏多结构超声分割数据集 | `K01_CAMUS` | 首发主力（结构名明确、单帧、官方患者级划分） |
| EchoNet-Dynamic 动态超声心动图数据集 | `K02_ECHONET_DYNAMIC` | 首发候选（LV 轮廓） |
| EchoNet-LVH 左室肥厚超声心动图数据集 | `K03_ECHONET_LVH` | 候选（PLAX 测量关键点/卡尺线，非轮廓） |
| SegRWMA 节段室壁运动异常数据集 | `N03_SEGRWMA` | 候选（二值掩码，2D 优先；节段级框待核） |
| U2-Bench 心脏子集 | `L01_U2BENCH_HEART` | 候选（原生 gt_bbox；来源/许可待核） |

## 9. 当前可用性

**有条件构建**（规范原文口径）。

## 10. 已核验事项

- CAMUS：`*_gt.nii.gz` 像素值实测 `{0,1,2,3}`（0=背景、1=LV 腔、2=心肌、3=左心房，见本地 README）；ED/ES 单帧 2,000 张；官方 split 400/50/50。
- EchoNet-Dynamic：zip 内 `FileList.csv`（10,030 行）与 `VolumeTracings.csv` 存在；`VolumeTracings.csv` 表头为 `FileName,X1,Y1,X2,Y2,Frame`；视频未解压。
- EchoNet-LVH：`MeasurementsList.csv` 46,699 行 / 12,000 个唯一视频文件名；`Calc` 6 种：`IVSd` 11,756、`LVPWd` 11,746、`LVIDd` 11,807、`LVIDs` 11,312、`LVPWs` 46、`IVSs` 32；`X1,X2,Y1,Y2` 为**测量卡尺线端点**，`Frame` 为对应帧；未解压。
- SegRWMA：解压后 `wallMotion/` 共 1,664 对 `image/label` nii.gz；`*_label.nii.gz` 为**二值掩码 {0,1}**，非逐节段多框；共 198 患者。
- U2-Bench：三个 `18_1.tsv` 各 102 行，字段含 `gt_bbox`（本轮已读列）。
- **各数据源原生 bbox 数为 0**：均需从 mask/轮廓/卡尺线派生或核实（历史报告与本地文件一致）。

## 11. 尚未核验事项

- CAMUS bbox 派生规则（坐标轴方向、归一化方式、是否取最小外接矩形、每结构类别的 bbox 数量）。
- EchoNet-Dynamic `VolumeTracings.csv` 的描记是否确为心内膜轮廓；每个视频的描记帧与 ED/ES 的精确语义。
- EchoNet-LVH 的 `X1,Y1,X2,Y2` 卡尺线如何映射为结构关键点/线段，`CalcValue` 的**单位与缩放**；`Frame` 与视频帧序号对应。
- SegRWMA `*_label.nii.gz` 二值掩码的解剖语义（是 LV 腔还是某节段感兴趣区）与帧/时相对应；节段级空间框不存在（仅患者级 xlsx 节段标签）。
- U2-Bench 与 CAMUS 的患者/来源重叠关系；`gt_bbox` 坐标系与语义；其 `media_ref` 宿主路径问题（根级 `18_1.tsv` 不存在，实际在三个子目录）。
- 患者级 split 与各数据集官方划分的对应（EchoNet-Dynamic/LVH 需核实患者键）。

## 12. 后续数据构建注意事项

- 按规范：可在各数据集原生标注范围内构建定位子任务；mask/轮廓转 bbox 时**固定转换规则**并记录派生过程（E4）。
- 各来源分别评估或在统一标签映射核验后联合训练；**不能将未标注结构当作阴性**。
- 优先使用本地已下载版本；严格按官方患者级划分；不得跨患者拼接。
- 不把 EchoNet-LVH 的测量卡尺线当成结构轮廓真值；不臆造未提供的解剖结构类别。
- T3 与 T1 分开建表：CAMUS 可同时具备切面标签与结构掩码，但本任务只关心结构与 bbox，不臆造切面标签。

## 13. 对应规范文档章节

- §2.1 核心任务总表（`ANATOMY_GROUNDING`）
- §3 T3 `ANATOMY_GROUNDING`（含监督可用性评估）
- §4.1 公开数据集（CAMUS / EchoNet-Dynamic / EchoNet-LVH / SegRWMA / U2-Bench 行）
- §5.1–§5.2 问题与答案格式
- §6.2 证据等级（E4 派生）
- §8 Stage 1（首发）、Stage 2
