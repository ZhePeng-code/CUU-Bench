# T1 · VIEW_CLASSIFICATION 标准切面识别数据集

> **任务**：心脏超声单张图像 10 类精细标准切面分类（闭集、单图、固定问题 + 10 候选选项，模型只输出正确选项字母 A–J）。
> **上位规范**：`心脏超声统一QA_VQA任务定义与标注规范_v0.4.7.md`；任务级实施说明：`T1_标准切面识别数据集构建实施说明_v1.1.md`（已归档至 `CUU-Bench-Tasks/docs/`）。
> **构建版本**：`t1_view_classification_build_v1.2.0` · **构建时间**：2026-12-27T13:02:02+08:00 · **mapping_version**：`T1_VIEW_MAPPING_v1.0.0` · **class_set_version**：`T1_10CLASS_TARGET_B`

## 1. 目录结构（最终交付仅包含以下内容）

```text
T1_VIEW_CLASSIFICATION/
├── data/
│   ├── train.jsonl
│   ├── val.jsonl
│   └── test.jsonl
├── metadata/
│   ├── dataset_info.json
│   └── label_schema.json
└── README.md
```

原始图像不存放在本目录，由独立媒体根目录 `T1_MEDIA_ROOT` 提供（见 §2）。

## 2. 路径配置

- 样本 `input.image[0]` 是相对媒体根目录 `T1_MEDIA_ROOT` 的 POSIX 相对路径（例：`CAMUS/images/patient0001/patient0001_2CH_half_sequence/00003.png`），**不含任何机器绝对路径**。
- 路径解析：`ABS_PATH = Path(config["profiles"][active_profile]["T1_MEDIA_ROOT"]) / sample["input"]["image"][0]`。
- 配置文件：`D:/超声数据集/CUU-Bench-Tasks/configs/data_roots.yaml`（`windows` profile 已配置 `T1_MEDIA_ROOT`；`linux` 为待配置占位符，迁移服务器时只改配置，不改 JSONL）。
- 当前 Windows profile 的 `T1_MEDIA_ROOT` 指向 `CUU-Bench-Tasks/derived_media/T1_VIEW_CLASSIFICATION/`，其下布局：

```text
T1_VIEW_CLASSIFICATION(媒体根)/
├── EV9V/images/<video_name>/<frame:05d>.jpg                              # 原始 JPEG 字节复制
├── CAMUS/images/<patient>/<patient>_<view>_half_sequence/<frame:05d>.png # NIfTI half_sequence 序列抽帧转 PNG
├── SegRWMA/images/<patient>-2D-<view>/<frame:05d>.png                    # NIfTI 2D序列抽帧转 PNG
├── EchoNet-Dynamic/images/<FileName>/<frame:05d>.png                     # AVI MJPEG 抽帧转 PNG (112×112)
└── EchoNet-LVH/images/<HashedFileName>/<frame:05d>.png                   # AVI MJPEG 抽帧转 PNG (原始分辨率)
```

## 3. 任务与样本格式（JSONL，UTF-8，每行一条）

固定问题文本（所有样本完全一致）：

```text
请判断输入的心脏超声图像对应的标准切面。请从以下10个选项中选择一个最合适的答案，只输出正确选项的字母（A-J）。
```

每条样本字段：

| 字段 | 类型 | 说明 |
|---|---|---|
| `sample_id` | string | 全局唯一稳定 ID：`T1_<source>_<video/series/file>_f<frame:05d>`；CAMUS 为 `T1_CAMUS_<patient>_<view>_f<frame:05d>`（`<view>` ∈ 2CH/4CH） |
| `task_id` | string | 固定 `"VIEW_CLASSIFICATION"` |
| `source_dataset` | string | `EV9V` / `CAMUS` / `SegRWMA` / `EchoNet-Dynamic` / `EchoNet-LVH` |
| `input.image` | array[string] | 长度恰为 1，图像相对 `T1_MEDIA_ROOT` 的路径 |
| `question` | string | 固定问题文本（见上） |
| `options` | object | 键 A–J 各一次；值为 `中文切面名称（CLASS_CODE）`，10 个统一类别各出现一次 |
| `option_order` | array[string] | 固定 `["A",...,"J"]`，显式记录展示顺序；不依赖 JSON 键顺序 |
| `target.answer` | string | 模型监督目标：该样本正确选项字母 A–J |
| `target.class_code` | string | 唯一权威医学真值（10 类代码之一）；`options[target.answer]` 解析出的代码必须等于它 |
| `split` | string | `train` / `val` / `test` |
| `raw_view_label` | string | 原始标签：EV9V 原始代码（PLHLA/…）；CAMUS 2CH/4CH；SegRWMA A2C/A3C/A4C；EchoNet 为数据集定义标记 `A4C_CINE` / `PLAX_CINE` |
| `unified_view_code` | string | 同 `target.class_code`（统一类别代码，便于溯源） |
| `mapping_version` | string | 标签映射版本 `T1_VIEW_MAPPING_v1.0.0` |
| `provenance` | object | 原始媒体引用 `original_media`（如 `N02_EV9V:Images.tar::Images/<video>/<frame>.jpg`、`K01_CAMUS:database_nifti/<patient>/<patient>_<view>_half_sequence.nii.gz`）、`video_id`/`series_id`/`patient_id`、`frame_index`（0-based）、`n_frames`、`timestamp_sec`（不可靠或不需要时为 null）、`sampling_rule`、`width`/`height`（派生图尺寸；CAMUS/SegRWMA/EchoNet 含） |

**选项随机化**：每条样本以 `seed=20261227` 与 `sample_id` 的 SHA-256 派生独立确定性随机数，将 10 个类别随机排列映射到 A–J；训练/验证/测试同样随机化；同一 `sample_id` 重复构建结果完全一致。**作答时只输出 A–J 单个字母，不输出类别代码或解释。**

## 4. 最终真实统计

- **总样本**：85233 条（train 67767 / val 9534 / test 7932）
- **实际类别数**：10 / 10（全部 10 类均有正式样本）

### 4.1 各 split × 类别分布

| 类别 | train | val | test | 合计 |
|---|---:|---:|---:|---:|
| `PLAX` | 34830 | 4056 | 1854 | 40740 |
| `PMPALA` | 957 | 138 | 264 | 1359 |
| `PSAX_MV` | 786 | 96 | 150 | 1032 |
| `PSAX_PM` | 549 | 123 | 168 | 840 |
| `PSAX_APICAL` | 951 | 150 | 216 | 1317 |
| `A4C` | 26547 | 4539 | 4758 | 35844 |
| `A5C` | 651 | 87 | 120 | 858 |
| `SC4C` | 585 | 60 | 105 | 750 |
| `A2C` | 1542 | 210 | 219 | 1971 |
| `A3C` | 369 | 75 | 78 | 522 |
| **合计** | 67767 | 9534 | 7932 | 85233 |

### 4.2 各 split × 来源分布

| 来源 | train | val | test | 合计 |
|---|---:|---:|---:|---:|
| EV9V | 10413 | 1653 | 2541 | 14607 |
| CAMUS | 2400 | 300 | 300 | 3000 |
| SegRWMA | 1089 | 216 | 231 | 1536 |
| EchoNet-Dynamic | 22395 | 3864 | 3831 | 30090 |
| EchoNet-LVH | 31470 | 3501 | 1029 | 36000 |
| **合计** | 67767 | 9534 | 7932 | 85233 |

### 4.3 类别 × 来源（全体）

| 类别            | EV9V | CAMUS | SegRWMA | EchoNet-Dynamic | EchoNet-LVH |    合计 |
| ------------- | ---: | ----: | ------: | --------------: | ----------: | ----: |
| `PLAX`        | 4740 |     0 |       0 |               0 |       36000 | 40740 |
| `PMPALA`      | 1359 |     0 |       0 |               0 |           0 |  1359 |
| `PSAX_MV`     | 1032 |     0 |       0 |               0 |           0 |  1032 |
| `PSAX_PM`     |  840 |     0 |       0 |               0 |           0 |   840 |
| `PSAX_APICAL` | 1317 |     0 |       0 |               0 |           0 |  1317 |
| `A4C`         | 3711 |  1500 |     543 |           30090 |           0 | 35844 |
| `A5C`         |  858 |     0 |       0 |               0 |           0 |   858 |
| `SC4C`        |  750 |     0 |       0 |               0 |           0 |   750 |
| `A2C`         |    0 |  1500 |     471 |               0 |           0 |  1971 |
| `A3C`         |    0 |     0 |     522 |               0 |           0 |   522 |

### 4.4 答案字母分布（各 split）

| split | A | B | C | D | E | F | G | H | I | J |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 6850 | 6733 | 6915 | 6743 | 6920 | 6613 | 6746 | 6708 | 6779 | 6760 |
| val | 938 | 929 | 942 | 968 | 953 | 927 | 960 | 926 | 1000 | 991 |
| test | 835 | 786 | 793 | 760 | 791 | 771 | 766 | 832 | 755 | 843 |

完整 类别×字母 交叉表见 `metadata/dataset_info.json → counts.by_split.<split>.class_x_answer_letter`。

### 4.5 各来源原始派生分辨率分布（本数据集不缩放）

| 来源 | 样本数 | 不同分辨率数 | 主要分辨率（样本数；最多列前 8 项） |
|---|---:|---:|---|
| EV9V | 14607 | 1 | 320x240 × 14607 |
| CAMUS | 3000 | 74 | 630x519 × 429；551x454 × 339；512x422 × 297；669x552 × 216；590x487 × 216；708x584 × 183；748x616 × 147；669x551 × 141；…（其余 66 种见 metadata） |
| SegRWMA | 1536 | 2 | 640x480 × 1275；800x600 × 261 |
| EchoNet-Dynamic | 30090 | 1 | 112x112 × 30090 |
| EchoNet-LVH | 36000 | 8 | 1024x768 × 25254；800x600 × 10593；512x384 × 78；1040x768 × 30；400x300 × 21；640x480 × 18；1016x708 × 3；1024x576 × 3 |

> 注：分辨率是各来源采集/发布时的原始形态，差异较大且与来源强相关；本数据集**不做统一缩放**，统一尺寸处理由下游 DataLoader / 模型图像处理器完成（见 §10）。完整分布见 `metadata/dataset_info.json → counts.resolution_by_source`。

## 5. 标签体系与原始映射

10 个统一类别代码（严格固定，不增不减）：

| 代码 | 中文名 | 英文名 |
|---|---|---|
| `PLAX` | 胸骨旁长轴切面 | Parasternal Long-Axis View |
| `PMPALA` | 肺动脉主干长轴切面 | Pulmonary Main Pulmonary Artery Long Axis View |
| `PSAX_MV` | 胸骨旁短轴二尖瓣水平切面 | PSAX at Mitral Valve Level |
| `PSAX_PM` | 胸骨旁短轴乳头肌水平切面 | PSAX at Papillary Muscle Level |
| `PSAX_APICAL` | 胸骨旁短轴心尖水平切面 | PSAX at Apical Level |
| `A4C` | 心尖四腔心切面 | Apical Four-Chamber View |
| `A5C` | 心尖五腔心切面 | Apical Five-Chamber View |
| `SC4C` | 剑突下四腔心切面 | Subcostal Four-Chamber View |
| `A2C` | 心尖二腔心切面 | Apical Two-Chamber View |
| `A3C` | 心尖三腔心（心尖长轴）切面 | Apical Three-Chamber / Apical Long-Axis View |

原始标签映射（详见 `metadata/label_schema.json → raw_to_unified_mapping`）：

| 来源 | 原始标签 | 统一类别 | 状态 | 说明 |
|---|---|---|---|---|
| EV9V | `PLHLA` | `PLAX` | mapped | EV9V raw/README.md: Parasternal Long Axis View |
| EV9V | `PASA` | — | excluded | EV9V 将 PSAX 细分为 PMVLSA/PPMLSA/PMASA 三个水平（即 T1 的 PSAX_MV/PSAX_PM/PSAX_APICAL，T1 采用 EV9V 这套细分标签）；PASA 仅标为 Parasternal Short Axis View、未注层面，无法确定属于哪一具体水平，不能猜测映射也不设 PSAX_GENERAL，故排除 EV9V 的 PASA 切面 |
| EV9V | `PMPALA` | `PMPALA` | mapped | 保留 EV9V 原始类别代码 PMPALA；英文全称 Pulmonary Main Pulmonary Artery Long Axis View（据 EV9V raw/README.md §Dataset Structure 9 类表原文核实） |
| EV9V | `PMVLSA` | `PSAX_MV` | mapped | EV9V 细分标签：Parasternal Short Axis View at Mitral Valve Level |
| EV9V | `PPMLSA` | `PSAX_PM` | mapped | EV9V 细分标签：Parasternal Short Axis View at Papillary Muscle Level |
| EV9V | `PMASA` | `PSAX_APICAL` | mapped | EV9V 细分标签：Parasternal Short Axis View at Apical Level |
| EV9V | `A4C` | `A4C` | mapped |  |
| EV9V | `A5C` | `A5C` | mapped |  |
| EV9V | `SC4C` | `SC4C` | mapped |  |
| CAMUS | `2CH` | `A2C` | mapped | 文件名/官方 README: apical 2-chamber |
| CAMUS | `4CH` | `A4C` | mapped | 文件名/官方 README: apical 4-chamber |
| SegRWMA | `A2C` | `A2C` | mapped | 仅 2D B-mode 子集；文件名视图标记 |
| SegRWMA | `A3C` | `A3C` | mapped |  |
| SegRWMA | `A4C` | `A4C` | mapped |  |
| EchoNet-Dynamic | `A4C_CINE` | `A4C` | mapped_dataset_defined | 官方数据页：全库 10,030 条 apical-4-chamber cine；无逐样本切面列 |
| EchoNet-LVH | `PLAX_CINE` | `PLAX` | mapped_dataset_defined | 官方数据页：全库 12,000 条 parasternal-long-axis cine；无逐样本切面列 |
| EchoVQA | `A4C_Good/A4C_Medium/A4C_Not_Good/Not_A4C/Lung_Artifact/A2C_Good/A4C_No_*` | — | isolated_unresolved | 逐样本审计未通过：标签为切面+质量+结构可见性混合类；无 LICENSE；own 上游/患者键不明；不得从 QA 文本或模型输出反推切面 |

- **明确排除 `PSAX_GENERAL`**。T1 的三个 PSAX 层面类别采用 **EV9V 的细分 PSAX 标签**：`PMVLSA→PSAX_MV`（二尖瓣水平）、`PPMLSA→PSAX_PM`（乳头肌水平）、`PMASA→PSAX_APICAL`（心尖水平）；EV9V 也是本数据集唯一提供 PSAX 细分层面的来源（其余四个来源不含 PSAX 样本）。EV9V 同时保留的 `PASA` 仅标为 Parasternal Short Axis View、未注明具体层面，无法确定属于哪一层面，不能猜测归入三个具体层面，也不另设 `PSAX_GENERAL`，因此**排除 EV9V 的 PASA 切面**（269 视频 / 37,248 帧），不进入任何具体 PSAX 类别。这不是因为 EV9V 划分粗，而是 EV9V 在三层面细分之外另有一个未分层的泛化类。
- `PMPALA` 英文全称 **Pulmonary Main Pulmonary Artery Long Axis View** 已按 EV9V 原始数据卡 `raw/README.md §Dataset Structure` 9 类表原文核实（英文与中文“肺动脉主干长轴切面”一致）；统一代码仍沿用 EV9V 原始代码 `PMPALA`。

## 6. 划分协议与可复现性

| 来源 | 划分依据 | 粒度 | 备注 |
|---|---|---|---|
| EV9V | 官方 `raw/{train,validation,test}_labeled.txt` | 视频（README 称患者级 504/72/127 患者） | `validation`→`val`；本地无患者键，无法独立复核患者级隔离；检查会话时间戳代理跨 split = 0 |
| CAMUS | 官方 `database_split/subgroup_*.txt` | 患者（400/50/50） | 本地已逐患者核对 |
| SegRWMA | **自建**（无官方划分）患者级 70/15/15，`seed=20261227` | 患者（最终 190 人） | 自建划分，非官方；同一患者所有序列/帧同一 split；最终患者数含空白帧/重复剔除后结果 |
| EchoNet-Dynamic | 官方 `FileList.Split`（TRAIN/VAL/TEST→train/val/test） | 视频（7,465/1,288/1,277） | 本地无患者键；官方视频级划分 |
| EchoNet-LVH | 官方 `MeasurementsList.split`（逐视频一致） | 视频（10,490/1,167/343） | 本地无患者键；官方视频级划分 |

**抽帧规则**： cine/序列类来源（EV9V、CAMUS、SegRWMA、EchoNet-Dynamic、EchoNet-LVH）统一 `uniform_center_k3`：
`idx_j = floor((j+0.5)*N/3), j=0,1,2`（0-based，N<3 时取全部帧，不复制）；同一 cine/序列/患者派生帧继承同一 split。
CAMUS 从每位患者 2CH/4CH 各一条 `*_half_sequence.nii.gz` 多帧序列（T=10–42）中抽取 3 帧，共 500 患者 × 2 视图 × 3 帧 = 3,000 条；不再单独纳入 ED/ES 静态帧（ED/ES 单帧本为 half_sequence 的首/尾帧，若同时纳入会造成重复）。具体序列 ID、帧索引与原始媒体路径均保留在每条样本 `provenance` 中。

**构建命令**（Python 3，依赖 numpy / Pillow / nibabel / PyAV / PyYAML）：

```bash
cd D:/超声数据集/CUU-Bench-Tasks
python scripts/t1_view_classification/build_t1.py --step extract --sources EV9V,CAMUS,SegRWMA,EchoNet-Dynamic,EchoNet-LVH --workers 4
python scripts/t1_view_classification/build_t1.py --step assemble
```

- 代码版本：`t1_view_classification_build_v1.2.0`；`build_t1.py` SHA-256：`f854059687621647d810a7c17229dc0a6b24943793628fe097f7751426393322`；选项随机种子 `20261227`；SegRWMA 自建划分种子 `20261227`。
- 中间抽取审计缓存在 `scripts/t1_view_classification/_work/`（非交付目录），含逐源抽取审计 JSON；交付目录不保留 `annotations/audits/indexes/splits` 等中间目录。

## 7. 排除与隔离摘要（详见 `metadata/dataset_info.json → exclusions`）

- **EV9V** · `psax_general_label_level_unspecified_in_ev9v_fine_taxonomy`：269 个视频 / 37248 帧（EV9V 原始 PASA 类） — EV9V 的 PSAX 划分较细：PMVLSA/PPMLSA/PMASA 分别对应二尖瓣/乳头肌/心尖水平，T1 的三个 PSAX 层面类别（PSAX_MV/PSAX_PM/PSAX_APICAL）即采用 EV9V 这套细分标签，EV9V 也是本数据集唯一提供 PSAX 细分层面的来源（其余四个来源不含 PSAX 样本）。EV9V 同时保留的 PASA 仅标为 Parasternal Short Axis View、未注明具体层面，无法确定属于哪一层，不能猜测归入任一层，也不另设 PSAX_GENERAL（闭集 10 类硬约束），因此排除 EV9V 的 PASA 切面，整视频排除、不进入任何具体 PSAX 类别。
- **SegRWMA** · `not_2d_bmode_subset`：LVO 567 序列 + MCE 568 序列（未纳入本轮 T1） — 实施说明 §3.1 限定 SegRWMA 仅使用 2D B-mode 子集并核验后使用；LVO（左室造影）与 MCE（心肌声学造影）非 2D B-mode，不纳入；另有 6 个非 2D 异常命名文件不涉及 2D 子集。
- **EchoVQA** · `mixed_labels_license_unclear_upstream_unclear`：14299 条映射（本地 own 图像 11473 张；withheld 2826 条） — category 为切面+质量+结构可见性混合类（非 T1 10 类纯切面标签）；目录无 LICENSE；own 帧上游/授权链与患者键不明；VQA 对话由 GPT-4o 生成不得反推切面；官方 split 粒度不可核。全部隔离待核验，不进入正式 split。
- **被排除的非 T1 来源（本地其他阶段数据集）** · `no_gold_view_labels_or_weak_only`：CardiacNet / EchoXFlow / RHD 等未纳入 — 不在实施说明 §3.1 T1 首轮优先审计清单：CardiacNet 无逐样本切面标签（仅疾病分组与四腔分割待核）；EchoXFlow view_classifier_probabilities 为自动分类器预测（弱标签，不得充当金标准）；RHD 无逐样本切面标签且仅部分下载。均不进入 T1。
- **构建期内容 QC（多来源）** · `blank_frame_and_exact_duplicate`：空白/常数帧 42 条（{'SegRWMA': 42}）；内容哈希完全重复去除 9 条（{'SegRWMA': 9}） — 逐图灰度统计检出全黑/常数帧（max-min<=2 或 std<1 或 max<5），无解剖信息且跨患者/跨视图标签冲突 → 排除；SHA-256 完全相同的重复图像（含 SegRWMA 跨患者/跨切面同名序列上游重复）按 test>val>train、sample_id 最小保留 1 条，其余排除并记录 kept_sample_id。v1.1.0 起 CAMUS 从 half_sequence 重新抽帧（3,000 条），复核无空白帧、无内容哈希重复。

## 8. 加载示例

```python
import json, yaml
from pathlib import Path
from PIL import Image

cfg = yaml.safe_load(open("D:/超声数据集/CUU-Bench-Tasks/configs/data_roots.yaml", encoding="utf-8"))
root = Path(cfg["profiles"][cfg["active_profile"]]["T1_MEDIA_ROOT"])

def load_split(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = json.loads(line)
            img = Image.open(root / s["input"]["image"][0]).convert("L")
            yield s, img

# 渲染 prompt（按 option_order 顺序）
def render_prompt(s):
    opts = "\n".join(f"{l}. {s['options'][l]}" for l in s["option_order"])
    return f"{s['question']}\n{opts}"

# 构造监督目标：target.answer 即正确字母；target.class_code 为权威类别
```

## 9. 评测协议（`scripts/t1_view_classification/evaluate_t1.py`）

1. 读取模型原始输出（JSONL：`{"sample_id":..., "output":"..."}`），校验是否为**单个合法 A–J 字母**；无效输出单独计数，不猜测纠正。
2. 按该样本 `options` 将字母映射回统一类别代码。
3. 与 `target.class_code` 比较，输出 Accuracy、Macro-F1、每类 Precision/Recall、混淆矩阵。
4. 按 `source_dataset` 分别报告，并报告各 split 的类别与答案位置分布。
5. 测试集不得用于训练、badcase mining、阈值调优或选项随机化策略选择；正式评测前冻结 `data/test.jsonl`、`label_schema.json` 与评测脚本。

## 10. 下游统一尺寸处理与对照实验原则（已确认）

本数据集**保留原始派生分辨率，不做统一缩放、拉伸或裁剪**，只记录每张图的真实尺寸。后续训练与评测必须遵循以下原则：

1. **原始图像保持不变**：不覆盖、不重编码 `derived_media/T1_VIEW_CLASSIFICATION/` 下的图像；任何尺寸变换都在读取后在线完成。
2. **T1 的统一尺寸处理放在 DataLoader / 模型图像处理器中**：数据集层不承担 resize。
3. **优先采用等比例缩放 + Padding**，而不是直接拉伸或中心裁剪：以保持心尖扇形/扇形声窗的几何比例和完整视野，避免裁掉心尖、房室瓣或侧壁等判别区域（CAMUS 等来源宽高比并非标准 4:3，直接拉伸会引入额外几何形变）。
4. **224、336、448 作为验证集对照实验的候选尺寸**：在验证集（val）上系统对比这三个输入尺寸，不改动 test；最终评测只跑预先选定的配置。
5. **最终选择需要结合 Qwen3-VL 的视觉处理机制和精细切面分类结果**：需要计算 Qwen3-VL 的 patch/视觉 token 网格与目标分辨率的对应关系（例如 resize 后 token 数、是否触发动态分辨率/分块、`resize + pad` 后有效前景占比），并以 10 类精细切面的验证集 Macro-F1、逐类 Recall（尤其 A3C/A5C/SC4C/PSAX_PM 等稀有类）和混淆矩阵作为选择依据，而不是只看总体 Accuracy 或单一尺寸惯例。
6. **保留来源分组评估**：统一分辨率只改变输入尺度，不能把不同来源的域差异（设备、增益、UI、扇形边界、声学纹理、标签先验）等同为消除；所有主结果与消融必须继续按 `source_dataset` 分层报告 Accuracy / Macro-F1 / 逐类指标，跨来源混合 Macro-F1 必须与来源分组指标同时呈现。

> 说明：以上是下游实验协议，不改变本数据集的 JSONL 或图像内容；本数据集的 `metadata/dataset_info.json → downstream_preprocessing_protocol` 同步记录同一组原则。

## 11. 许可、引用与限制

### 许可摘要

| 来源 | 本地版本 / 数据卡 | 许可 | 使用约束 |
|---|---|---|---|
| EV9V | `N02_EV9V/raw/README.md`（CC BY 4.0；5,138 视频 / 910,579 帧 / 9 类） | CC BY 4.0 | 署名；仅研究用途，非临床诊断 |
| CAMUS | `CAMUS_public/README.md` + `database_split/LICENSE_TERMS.md` | CC BY-NC-SA 4.0 | 非商业研究；必须引用 Leclerc et al., IEEE TMI 2019；需接受 CREATIS 条款 |
| SegRWMA | `N03_SegRWMA/extracted/.../wallMotion`（本地 198 患者；2D 529 序列） | CC BY-NC 4.0（Kaggle 条款） | 非商业研究；署名 |
| EchoNet-Dynamic | zip 内 `FileList.csv`；官方页 echonet.github.io/dynamic（2026-12-27 核对） | Stanford EchoNet-Dynamic Research Use Agreement | 研究用途；不得再分发 |
| EchoNet-LVH | zip 内 `MeasurementsList.csv`；官方页 echonet.github.io/lvh（2026-12-27 核对） | Stanford EchoNet-LVH Research Use Agreement | 研究用途；不得再分发 |

### 限制（必须随数据阅读）

1. **EchoNet-Dynamic / EchoNet-LVH 切面为数据集级定义证据**（全库单一 A4C / PLAX cine），无逐样本人工切面标注列；帧级标签继承自 cine 级定义，不等同于逐帧人工复核。需要人工抽检时可查阅 `metadata/dataset_info.json → quality_audit` 与构建脚本记录。
2. **患者级隔离**：仅 CAMUS 可依据患者 ID 验证患者级划分；SegRWMA 自建患者级划分；EV9V 本地无患者键（官方称患者级 504/72/127，无法独立复核）；EchoNet-Dynamic/LVH 无患者键（官方视频级划分）。跨来源患者重叠无法用本地 ID 核验，**未知**，不得宣称已跨库患者级去重。
3. **类别不均衡**：EchoNet 两个来源贡献大量 A4C/PLAX，稀有类（A3C、A5C、SC4C、PSAX_PM 等）主要/仅由 EV9V 或 SegRWMA 提供；未通过复制或重采样凑均衡。
4. **格式/域差异**：分辨率 112×112 ～ 1181×973（CAMUS 内部 74 种、EchoNet-LVH 8 种、SegRWMA 2 种、EV9V 固定 320×240、EchoNet-Dynamic 固定 112×112），本数据集保留原始派生尺寸不做缩放；来源方向已修正为直立扇形显示（CAMUS transpose；SegRWMA rot90(T,2)），但设备 UI、增益、声窗与扇形边界差异保留，属真实域差异；下游按 §10 等比例缩放+padding 并在来源分组下报告结果。
5. **EchoVQA 未纳入**：混合 view+quality 标签、无 LICENSE、own 上游与患者键不明、QA 由 GPT-4o 生成，不能作为切面金标准（隔离，不计入）。
6. **`PMPALA` 命名依据**：英文全称 **Pulmonary Main Pulmonary Artery Long Axis View** 已由 EV9V 原始数据卡 `raw/README.md §Dataset Structure` 9 类表核实，`name_en` 已填入（同时保留证据字段 `name_en_evidence`）；统一类别代码仍沿用 EV9V 原始代码 `PMPALA`。
7. **SegRWMA 上游内容缺陷**：抽样帧中检出 42 张全黑/常数空白帧（跨患者/跨视图同哈希）；`patient26↔27`（A3C/A4C）与 `patient102↔103`（A4C）整段序列抽帧字节完全相同（疑似重复患者记录）。已排除空白帧并按内容哈希保留唯一副本（优先 test/val，其次 train sample_id 最小），但无法排除未被抽中的帧中的其他上游重复或患者 ID 错标。
8. **CAMUS 采样口径（v1.1.0 更新）**：CAMUS 原先仅纳入 ED/ES 静态单帧（2,000 条），v1.1.0 起改为从每患者 2CH/4CH 的 `*_half_sequence.nii.gz` 多帧序列按 `uniform_center_k3` 抽 3 帧（共 3,000 条），与其他 cine 来源一致；ED/ES 静态帧不单独纳入（为 half_sequence 首/尾帧，避免重复）。新 CAMUS 抽帧未检出空白帧或内容哈希重复；原始静态帧上游 `patient0033_4CH_ED`↔`patient0068_4CH_ED` 同哈希问题不再影响本轮抽帧结果。新 CAMUS 抽帧与全库其他来源哈希交叉核对无重复。

### 引用

- EV9V: Gou B, et al. Spatio-Temporal Fusion Model for Standard View Classification of Echocardiographic Videos. arXiv:2606.17437 (2026). Hugging Face `bgx666/EV9V`.
- CAMUS: Leclerc S, et al. Deep Learning for Segmentation using an Open Large-Scale Dataset in 2D Echocardiography. IEEE TMI 2019;38(9):2198-2210. doi:10.1109/TMI.2019.2900516.
- SegRWMA: Xiaowei Xu, et al. Segment-level Assessment of Regional Wall Motion Abnormality from Echocardiography Images (GitHub). 
- EchoNet-Dynamic: Ouyang D, et al. video-based deep learning algorithm for echocardiographic assessment of cardiac function. Nature 2020.
- EchoNet-LVH: Duffy G, et al. JAMA Cardiology 2022.
- TTE 切面命名参考：Mitchell C, et al. ASE Guidelines, JASE 2019.
