# T4. CARDIAC_PHASE_LOCALIZATION —— 心动周期关键相位定位

> 规范依据：`D:\超声数据集\V1\心脏超声统一QA_VQA任务定义与标注规范_v0.4.4.md`（文件名 v0.4.4；正文标题 v0.4.3，版本不一致见 `../../docs/version_decision.md`）。
> 本文件状态：任务工程骨架（2026-12-26），**尚未构建正式样本/索引/划分**。

## 1. Task ID 和名称

- Task ID：`CARDIAC_PHASE_LOCALIZATION`
- 名称：心动周期关键相位定位
- 优先级：P1（核心任务总表），监督可用性为强

## 2. 任务目标

利用 cine 的时间变化定位舒张末期（ED）和收缩末期（ES），检验模型是否理解左室容积随心动周期变化的动态过程。

## 3. 输入形式

- 单 Cine（动态视频，规范主要粒度 `single_cine`）。
- 规范示例问题：`请分别定位该视频中的舒张末期和收缩末期帧。`

## 4. 输出形式

- `ED_frame_index`、`ES_frame_index`；可选输出置信度。
- 评估口径：帧索引绝对误差、允许窗口内命中率、相位排序正确率。

## 5. 规范定义的监督信号

- 明确的帧级关键帧索引监督：
  - EchoNet-Dynamic：LargeIndex/SmallIndex 及对应关键帧/轮廓；
  - SegRWMA：明确标注的 ED/ES 帧。
- 监督范围：EchoNet-Dynamic 可支持其原始视频和定义下的 ED/ES 定位；SegRWMA 可补充其抽样帧标注，但不能把稀疏标注扩展成逐帧真值。
- 排除：CAMUS 静态 ED/ES 图像**不能**用于训练"从 cine 定位相位"；其 ED/ES 元数据只用于样本索引或单帧条件信息。
- 不允许把文件名中的 `ED/ES` 当作视觉模型已经识别相位的证据。

## 6. 证据强度

**强**（规范 T4 监督可用性评估）。

## 7. 监督完整度

**较完整**。

## 8. 关联数据源

| 数据源 | 逻辑数据源 ID | 角色 |
|---|---|---|
| EchoNet-Dynamic 动态超声心动图数据集 | `K02_ECHONET_DYNAMIC` | 主数据源（ED/ES 关键帧索引及轮廓） |
| SegRWMA 节段室壁运动异常数据集 | `N03_SEGRWMA` | 补充候选（ED/ES 帧标注，须先核验） |
| CAMUS 心脏多结构超声分割数据集 | `K01_CAMUS` | **不用于本任务**（静态 ED/ES 单帧；仅作索引/条件信息） |

## 9. 当前可用性

**可直接构建（按原始标签定义）**（规范原文口径）。

## 10. 已核验事项

- EchoNet-Dynamic `FileList.csv`：10,030 行；列为 `FileName,EF,ESV,EDV,FrameHeight,FrameWidth,FPS,NumberOfFrames,Split`；**无 ED/ES 帧索引列**；`Split` = TRAIN 7,465 / VAL 1,288 / TEST 1,277。
- EchoNet-Dynamic `VolumeTracings.csv`：表头 `FileName,X1,Y1,X2,Y2,Frame`，带 `.avi` 的 FileName；视频未解压。
- 规范提到的 `LargeIndex/SmallIndex` 字段**未出现在本地 zip 内 CSV 列表中**（zip 仅含 `FileList.csv`、`VolumeTracings.csv` 与视频），需要进一步核实其来源/版本或从描记 Frame 推导的方式。
- SegRWMA：本地解压内容为 `wallMotion/*.nii.gz`（4D 序列 `(640,480,100)`）+ `wall_motion_gt.xlsx`；xlsx 为患者级 6 壁 × 3 段室壁运动异常标签（无逐帧相位索引列，本轮已读表头与内容）。
- EV9V 每视频帧数记录存在于 `_tools/_ev9v_frame_counts.json`（未用于本任务）。

## 11. 尚未核验事项

- `LargeIndex/SmallIndex` 在本地 EchoNet-Dynamic 版本中的实际出处，或由 `VolumeTracings.csv` 的 `Frame` 推导 ED/ES 的规则（每视频 2 个 Frame 的先后顺序、ED/ES 判别方式）。
- `VolumeTracings.Frame` 与实际视频帧序号的一致性；抽帧/帧率处理是否改变索引。
- EchoNet-Dynamic 官方 split 的患者级隔离依据（CSV 无患者键字段）。
- SegRWMA 是否标注 ED/ES 及中间帧、帧索引与 nii.gz 4D 序列的时相对应关系（规范称其标注 ED/ES，但本地 xlsx 未见相位字段，需核实）。
- 视频解压与抽帧后帧号偏移。

## 12. 后续数据构建注意事项

- 优先使用 EchoNet-Dynamic 原始官方 train/val/test 标签；SegRWMA 作为独立补充来源并先核验帧索引。
- 输出帧索引误差与容许窗口命中率；按原始帧定义处理，不因抽帧改写真值。
- 不得将 CAMUS 静态 ED/ES 图像纳入本任务训练；不得依据文件名 ED/ES 声称视觉识别相位。
- 按患者级隔离，同一视频帧不跨 split。

## 13. 对应规范文档章节

- §2.1 核心任务总表（`CARDIAC_PHASE_LOCALIZATION`）
- §3 T4 `CARDIAC_PHASE_LOCALIZATION`（含监督可用性评估）
- §4.1 公开数据集（EchoNet-Dynamic / SegRWMA 行）
- §5.1–§5.2 问题与输出 schema（帧索引）
- §6.2 证据等级、§6.3 来源谱系与去重
- §8 Stage 2
