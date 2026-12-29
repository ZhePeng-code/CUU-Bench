# T1 · VIEW_CLASSIFICATION 标准切面识别数据集 构建与审计报告

- 构建日期：2026-12-27（UTC+8）
- 任务目录：`D:/超声数据集/CUU-Bench-Tasks/tasks/T1_VIEW_CLASSIFICATION/`
- 媒体根目录：`D:/超声数据集/CUU-Bench-Tasks/derived_media/T1_VIEW_CLASSIFICATION/`（配置键 `T1_MEDIA_ROOT`，见 `configs/data_roots.yaml`）
- 代码：`scripts/t1_view_classification/build_t1.py`、`build_t1_assemble.py`、`evaluate_t1.py`；抽取审计/缓存：`scripts/t1_view_classification/_work/`
- 任务实施说明归档：`docs/T1_标准切面识别数据集构建实施说明_v1.1.md`（原位于任务目录，归档后交付目录仅含 `data/`、`metadata/`、`README.md`）
- 构建版本：`t1_view_classification_build_v1.2.0`（v1.1.0 相对 v1.0.0：CAMUS 改为从 `*_half_sequence.nii.gz` 多帧序列按 `uniform_center_k3` 抽帧；新增下游统一尺寸处理原则；元数据新增各来源原始分辨率分布。v1.2.0：PMPALA 英文全称据 EV9V 原始数据卡填回并附证据；修正 PASA 排除原因表述，明确 PSAX 细粒度标签来自 EV9V）
- 最终验收：**PASS**（7/7 自动硬检查通过，0 FAIL / 0 WARN）

## 1. 最终规模

| 来源 | 原始可映射材料 | 抽帧/导出规则 | 构建期 QC 排除 | 最终样本 |
|---|---|---|---:|---:|
| EV9V | 5,138 视频 / 910,579 帧（9 类专家视频级标签，三层医师质控）；剔除 PASA 269 视频后 4,869 视频 | 每视频 uniform_center_k3 | 0 | 14,607 |
| CAMUS | 500 患者 × 2 视图 = 1,000 条 `half_sequence` 多帧序列（T=10–42；官方 400/50/50 患者划分） | 每序列 uniform_center_k3（NIfTI (H,W,T) 抽 3 帧，转置为直立） | 0 | 3,000 |
| SegRWMA | 194 患者 2D B-mode 529 序列（A2C 162 / A3C 180 / A4C 187） | 每序列 uniform_center_k3 | 42 空白帧 + 9 内容重复 | 1,536 |
| EchoNet-Dynamic | 10,030 视频（官方 TRAIN 7,465 / VAL 1,288 / TEST 1,277） | 每视频 uniform_center_k3 | 0 | 30,090 |
| EchoNet-LVH | 12,000 视频（官方 train 10,490 / val 1,167 / test 343） | 每视频 uniform_center_k3 | 0 | 36,000 |
| **合计** | | | **51** | **85,233** |

split：train **67,767** / val **9,534** / test **7,932**。

类别分布：PLAX 40,740；A4C 35,844；A2C 1,971；PMPALA 1,359；PSAX_APICAL 1,317；PSAX_MV 1,032；A5C 858；PSAX_PM 840；SC4C 750；A3C 522。10 类均有正式样本；EchoNet 两源主导 PLAX/A4C，稀有类主要来自 EV9V/SegRWMA/CAMUS，未做复制或重采样凑平衡。

## 2. 逐源核验结论

### EV9V（标签证据最强）
- 本地 `raw/README.md`：CC BY 4.0；5,138 视频、910,579 帧、9 类、703 患者；统一 30 fps；官方逐帧 JPEG `Images/{video_name}/{frame}.jpg`；官方三份 split 文件（3,683 / 567 / 888 视频），README 称按患者划分 504/72/127。
- 本地标签文件逐行解析：9 个原始代码频数 `A4C 1237, A5C 286, PASA 269, PLHLA 1580, PMASA 439, PMPALA 453, PMVLSA 344, PPMLSA 280, SC4C 250`；视频名无重复。
- 流式通读 `Images.tar`：实际成员 910,579 帧 / 5,138 视频，与索引及 README 完全一致；选中帧 14,607 张 JPEG 魔数全部有效。
- 映射：`PLHLA→PLAX`，`PMVLSA→PSAX_MV`，`PPMLSA→PSAX_PM`，`PMASA→PSAX_APICAL`，`PMPALA→PMPALA`（英文全称 **Pulmonary Main Pulmonary Artery Long Axis View**，据本地 `raw/README.md §Dataset Structure` 9 类表原文核实：“PMPALA | Pulmonary Main Pulmonary Artery Long Axis View”；统一代码保留原始缩写 PMPALA），`A4C/A5C/SC4C` 原样。
- `PASA` 排除说明（修正）：**EV9V 的 PSAX 划分较细**，原始标签明确区分 `PMVLSA`（二尖瓣水平）、`PPMLSA`（乳头肌水平）、`PMASA`（心尖水平）；T1 的三个 PSAX 层面类别（`PSAX_MV`/`PSAX_PM`/`PSAX_APICAL`）即采用 EV9V 这套细分标签，EV9V 也是本数据集唯一提供 PSAX 细分层面的来源（其余四个来源不含 PSAX 样本）。EV9V 同时保留的 `PASA` 仅标注为 `Parasternal Short Axis View`、未注明具体层面，无法确定它属于上述哪一层；不能猜测归入任一具体层面，也不能另设 `PSAX_GENERAL`（闭集 10 类硬约束），故排除 **EV9V 的 PASA 切面**（269 视频 / 37,248 帧），不进入任何具体 PSAX 类别。
- 局限：本地无患者键；官方 split 视频无跨 split；用视频名时间戳前缀作检查会话代理，682 个会话代理组跨 split = 0；不能独立复核患者级隔离。

### CAMUS（v1.1.0：改为 half_sequence 多帧序列抽帧）
- 本地 500 患者目录，每患者 2 视图各 1 条 `*_half_sequence.nii.gz`（1,000 条多帧序列），另有 2,000 个 `{2CH,4CH}_{ED,ES}.nii.gz` 静态单帧。官方 `database_split/subgroup_*.txt` 恰好覆盖 500 患者，400/50/50，无重复。
- 原始数据说明（本地 `CAMUS_public/README.md` §3）：`half_sequence` 为心动周期前半段（ED→ES，收缩期）多帧序列；ED/ES 静态单帧就是该序列的首/尾帧（已抽查 patient0001/0002/0033/0068/0005 核验，patient0068 的 4CH 序列在文件中为反向存储：ED 在第 36 帧、ES 在第 1 帧，不影响视图标签）。
- 采样：`half_sequence` 数组形状 `(H,W,T)` float32，T=10–42（500 患者 × 2 视图 = 1,000 条序列）；每序列按 `uniform_center_k3` 取 3 帧（全部序列 N≥10，均取满 3 帧，不复制）；共 3,000 条（2CH→A2C 1,500 / 4CH→A4C 1,500；train 2,400 / val 300 / test 300；覆盖 500 患者 / 1,000 序列）。ED/ES 静态帧不单独纳入（避免与序列首/尾帧重复）。
- 方向核验：`arr[:,:,t]` 单帧为 (H_raw,W_raw)，转置 `.T` 后为直立扇形显示（`transpose(arr[:,:,t].T)`；已目视抽检 patient0001 2CH_f00003 等）。
- 单位/范围：float32 强度范围 [0,255]，`rint/clip→uint8` 导出灰度 PNG，不缩放；分辨率 74 种（630×519 等，与源设备一致）。
- 构建期 QC：3,000 帧零解码失败、0 空白帧、0 内容哈希重复（含与全库其他来源交叉比对）；原静态帧上游 `patient0033_4CH_ED`↔`patient0068_4CH_ED` 同哈希问题不再影响本轮抽帧结果。
- provenance：`patient_id`、`series_id`（如 `patient0001_2CH_half_sequence`）、`view`、`frame_index`（0-based，序列顺序）、`n_frames`、`timestamp_sec=null`（未使用时间戳）、`sampling_rule=uniform_center_k3`、`orientation_transform`、`source_width/source_height`、`width/height`、`original_media=K01_CAMUS:database_nifti/<patient>/<patient>_<view>_half_sequence.nii.gz`。

### SegRWMA
- `wallMotion` 清单：2D 529 序列（194 患者；2D/LVO/MCE 图像分别 529/567/568；另有 6 个非 2D 异常命名文件）。仅 2D 子集纳入；2D 文件名 529 个全部匹配 `patient{N}-2D-{A2C,A3C,A4C}_{image,label}.nii.gz`，无 `--`/不确定污染；label 文件均存在且形状一致。
- 帧数 40–329；数组形状 `(640,480,T)` uint8；方向变换 `rot90(arr[:,:,t].T, 2)` 得直立 640×480（已目视抽检 patient1-2D-A3C、patient102-2D-A4C）。
- 无官方 split 文件：按患者 ID 排序后用 `random.Random(20261227)` 打乱，前 136 患者 train、29 val、29 test（70/15/15）；同患者全部序列/帧同一 split（非官方划分，已明确标注）。
- **上游缺陷（重要）**：
  - 抽样帧中 42 张全黑/近黑空白帧（34 张全 0 + 8 张 max=1），集中在 patient81/84/112/130/166 的 14 个序列；同一全黑帧在不同患者/不同视图（A2C/A3C/A4C）下字节相同 → 无解剖信息且标签冲突，全部排除。
  - 空白帧排除后 4 名患者（81/112/130/166）无剩余样本；最终覆盖 190 患者（train 132 / val 29 / test 29）。
  - patient26 与 patient27 的 A3C、A4C 序列各 3/3 抽样帧字节完全一致；patient102 与 patient103 的 A4C 3/3 抽样帧字节完全一致（疑似上游重复患者记录）。按内容哈希每对保留 1 份（保留 test 侧：patient26/102），排除 train 侧 9 条。
  - 最终 1,536 条（A2C 471 / A3C 522 / A4C 543）。

### EchoNet-Dynamic
- zip：10,030 AVI（112×112），`FileList.csv` 10,030 行，Split：TRAIN 7,465 / VAL 1,288 / TEST 1,277（逐视频）；FPS/NumberOfFrames 可用。
- 官方数据页（2026-12-27 访问核对）：全库 10,030 apical-4-chamber echocardiography videos；无逐样本切面列 → 数据集定义级 A4C 证据。
- 解码：AVI stream.frames 与 FileList.NumberOfFrames 10,030/10,030 一致；PyAV `seek(pts=target)` 实测精确返回目标帧 PTS；全部 10,030 视频解码成功，0 失败；输出 30,090 张 112×112 PNG。
- 局限：无患者键，仅官方视频级 split；帧标签继承 cine 级数据集定义，非逐帧人工复核。

### EchoNet-LVH
- zip：12,000 AVI（分辨率分布 1024×768 8,418 / 800×600 3,531 / 512×384 26 / 1040×768 10 / 400×300 7 / 1016×708 1 / 640×480 6 / 1024×576 1）；`MeasurementsList.csv` 46,699 行、12,000 唯一 HashedFileName，每视频所有行 split 唯一一致，与 zip 内 AVI 一一对应。
- 官方 split：train 10,490 / val 1,167 / test 343 视频。官方数据页（2026-12-27 访问核对）：全库 12,000 parasternal-long-axis echocardiography videos → 数据集定义级 PLAX 证据。
- T1 仅读取 HashedFileName 与 split 两列；不读取/写出 CalcValue/Frames/FPS 等字段（不涉及 T6 报告的疑似 PHI 行）。
- 解码：12,000 视频全部成功，0 失败；输出 36,000 张原始分辨率 PNG；AVI 容器时间基与 CSV FPS 不一致，统一 `timestamp_sec=null`，仅记录 0-based `frame_index` 与 `n_frames`。
- 局限：无患者键，仅官方视频级 split；帧标签继承 cine 级数据集定义。

### EchoVQA（隔离，未纳入）
- 本地 EchoVQA：`category_mapping.json` 14,299 条；本地 own 图像 11,473 张；withheld 2,826 条；类别 5 类：A4C_Good 7,263 / A4C_Not_Good 2,754 / A4C_Medium 818 / Lung_Artifact 357 / Not_A4C 281（映射全量统计）；本地图像全部为 `own` 来源。
- 排除理由：1) 标签为切面+质量+结构可见性混合类，非 T1 10 类纯切面金标准；2) 目录无 LICENSE 文件，README 仅说明 own 帧随发布提供，无明确授权条款；3) own 帧采集/伦理/患者键不明，官方 split 无法核实患者级；4) 上游重复关系未知；5) README/`generate.py` 表明 VQA 对话由 GPT-4o 生成，不得用 QA 文本或模型输出反推切面。→ 全部隔离待核验，不进入任何 split。

### 其他本地来源
- CardiacNet（无逐样本切面标签，仅疾病分组/四腔分割待核）、EchoXFlow（`view_classifier_probabilities` 为自动分类器弱预测，不得作金标准）、RHD（无逐样本切面标签且仅部分下载）等不在 §3.1 T1 优先审计清单或缺少金标准/完整材料，本轮未纳入。

## 3. 标签映射与选项规范执行
- 统一 10 类 `CLASS_CODES`：PLAX、PMPALA、PSAX_MV、PSAX_PM、PSAX_APICAL、A4C、A5C、SC4C、A2C、A3C；不含 `PSAX_GENERAL`。
- `PMPALA`：英文全称已按 EV9V 原始数据卡 `raw/README.md §Dataset Structure` 9 类表原文核实为 **Pulmonary Main Pulmonary Artery Long Axis View**，`label_schema.json` 中 `name_en` 已填回并附 `name_en_evidence`；统一代码保留 EV9V 原始缩写 `PMPALA`，不再出现“未核实/不扩写”表述。
- PSAX 标签来源与 PASA 排除原因已结构化写入 `label_schema.json → psax_label_source_and_exclusion_reason` 与 `dataset_info.json → psax_label_source_and_exclusion_reason`：**细粒度三层面标签来自 EV9V**（PMVLSA→PSAX_MV、PPMLSA→PSAX_PM、PMASA→PSAX_APICAL）；EV9V 的 PASA 未标层面，排除 EV9V 的该切面；不设 `PSAX_GENERAL`。
- 固定问题文本与 `label_schema.json`、`dataset_info.json` 一致；选项值统一 `中文切面名称（CLASS_CODE）`。
- 每条样本对 10 类按 `SHA-256("20261227|"+sample_id)` 派生独立确定性随机排列到 A–J（train/val/test 同样随机化）；`options[target.answer]` 解析代码 == `target.class_code` 已对全部 85,233 条校验。
- 答案字母边际分布（train 6,613–6,920 / val 926–1,000 / test 755–843；全体 8,311–8,664）；按类别的字母分布检查通过（大样本类 max/min≤1.8；小样本类抽样波动在预期范围内）。

## 4. 构建期内容 QC 与硬性检查（全部 PASS）

| 检查 | 结果 | 说明 |
|---|---|---|
| schema_and_option_consistency | PASS | 85,233 条；schema 错误 0；重复 sample_id 0 |
| label_and_provenance | PASS | 无 PSAX_GENERAL；无 EV9V PASA；全部样本具 `original_media` 与 `sampling_rule` |
| counts_match_extraction_audits | PASS | 各源最终计数 = 抽取审计 − 构建期 QC 排除（51：SegRWMA 42 空白帧 + 9 重复） |
| image_paths_exist_readable_nonempty | PASS | 85,233 张全部存在、PIL verify+load 成功、尺寸与 provenance 一致；JPEG 14,607 / PNG 70,626；84 种像素尺寸 |
| group_split_leakage | PASS | 28,101 个分组键（视频/序列/患者）跨 split = 0；EV9V 会话代理跨 split = 0 |
| exact_hash_duplicate_audit_after_dedup | PASS | 去重前 9 组重复（均为 SegRWMA 跨患者同名序列，每组 2 张）；去重后 85,233 唯一哈希，重复 0 |
| answer_position_distribution_sanity_per_class | PASS | 各类别内答案字母近似均匀（含小样本波动容差） |

图像内容 QC：逐图统计 uint8 灰度 min/max/std 与 SHA-256；空白判定 `max-min<=2 或 std<1 或 max<5`；内容完全重复按 `test>val>train → sample_id 最小` 保留一条。完整逐条排除清单（sample_id、来源、原因、保留对象）见 `metadata/dataset_info.json → exclusions.build_time_content_qc`。

## 5. 关键限制（详见 dataset_info.json → limitations）
1. EchoNet-Dynamic / EchoNet-LVH 为数据集级单一视图定义（A4C / PLAX cine），无逐样本人工切面列，帧标签为数据集定义级继承（B 级证据），不等同逐帧专家复核。
2. 患者级隔离仅在 CAMUS（官方患者级）与 SegRWMA（自建患者级）可验证；EV9V 本地无患者键；EchoNet 两源无患者键；跨来源患者重叠未知（EchoNet-Dynamic 与 EchoNet-LVH 同属 Stanford 体系，交叉未排除）。
3. SegRWMA 存在上游同图跨患者/跨视图重复（含空白帧）与疑似重复患者序列（26↔27、102↔103）；已按抽帧内容哈希清理，但未抽中帧的重复无法保证排除。
4. 未做系统性人工逐图医学复核；构建期仅少量抽检目视（方向/切面外观/空白帧确认）。
5. 类别/来源不均衡保留真实分布；各来源原始派生分辨率差异大（112×112 ～ 1181×973：EV9V 固定 320×240；CAMUS 3,000 条覆盖 74 种；SegRWMA 2 种；EchoNet-Dynamic 固定 112×112；EchoNet-LVH 8 种），设备 UI/增益/边界差异保留；本数据集不做统一缩放或增强，统一尺寸处理放在下游 DataLoader/模型图像处理器（见 §5.1）。
6. 评测必须按来源分层报告；不得将不同来源互称独立外部验证；test 集冻结后不得用于调参。
7. CAMUS v1.1.0 改从 `half_sequence` 抽帧后不再单独纳入 ED/ES 静态单帧；原静态帧上游重复（patient0033↔0068 4CH_ED）不再影响抽样，新抽帧无空白帧/无哈希重复。

## 5.1 下游统一尺寸处理与对照实验原则（用户确认，v1.1.0 记录）
1. **原始图像保持不变**：不覆盖、不重编码派生图像；所有尺寸变换在读取后在线完成。
2. **T1 的统一尺寸处理放在 DataLoader / 模型图像处理器中**：数据集层不做 resize。
3. **优先采用等比例缩放 + Padding**，而不是直接拉伸或中心裁剪。
4. **224、336、448 作为验证集对照实验的候选尺寸**（在 val 上对照，不改动 test）。
5. **最终选择需要结合 Qwen3-VL 的视觉处理机制和精细切面分类结果**（视觉 token/patch 网格、动态分辨率/分块行为、10 类精细切面 val Macro-F1、逐类 Recall、混淆矩阵）。
6. **保留来源分组评估**：统一分辨率只改变输入尺度，不能等同于消除数据来源偏差；主结果与消融继续按 `source_dataset` 分层报告。

以上原则已同步写入 `README.md §10` 与 `metadata/dataset_info.json → downstream_preprocessing_protocol`，并在 `counts.resolution_by_source` 记录各来源原始分辨率分布。

## 6. 复现
```bash
cd D:/超声数据集/CUU-Bench-Tasks
python scripts/t1_view_classification/build_t1.py --step extract --sources EV9V,CAMUS,SegRWMA,EchoNet-Dynamic,EchoNet-LVH --workers 4
python scripts/t1_view_classification/build_t1.py --step assemble
python scripts/t1_view_classification/evaluate_t1.py --split test --pred predictions_test.jsonl
```
- 媒体根目录仅作为 `T1_MEDIA_ROOT` 配置项存在；JSONL 中 `input.image` 全部为相对路径，无本机绝对路径。
- 抽取缓存：`_work/extracted_*.jsonl`（逐样本抽取记录）、`audit_*.json`（逐源审计）、`image_qc_cache.json`（逐图 QC 与哈希缓存）、`ev9v_tar_index.json`（tar 索引）。