# T1 阶段总结：Baseline 评估与 SFT 训练体系建设

> 日期：2026-12-27 · 项目根目录：`/data/pz/CUU-Bench-Tasks`
> 本报告区分「已实际验证」「已准备未验证」「未完成」「问题与限制」，所有指标均来自真实运行结果。

---

## 1. 阶段一：项目、数据、模型与环境检查

### 1.1 项目结构（实际核查）

```text
/data/pz/CUU-Bench-Tasks/
├── configs/data_roots.yaml                  # 路径映射（linux profile 已配置实际路径）
├── tasks/T1_VIEW_CLASSIFICATION/
│   ├── data/{train,val,test}.jsonl          # 67767 / 9534 / 7932
│   ├── metadata/{dataset_info.json,label_schema.json}
│   └── README.md
├── derived_media/T1_VIEW_CLASSIFICATION/    # 图像媒体根（EV9V/CAMUS/SegRWMA/EchoNet-Dynamic/EchoNet-LVH）
├── evaluate/                                # 本阶段新建
├── train/                                   # 本阶段新建
└── docs/, scripts/                          # 阶段1数据集构建产物（未改动）
```

### 1.2 数据集核查结论（全部通过，未修改任何原始数据）

- 样本数：train 67767 / val 9534 / test 7932，合计 85233，与 `dataset_info.json` 一致。
- 类别：`label_schema.json` 固定 10 类 `class_codes_ordered = [PLAX, PMPALA, PSAX_MV, PSAX_PM, PSAX_APICAL, A4C, A5C, SC4C, A2C, A3C]`，测试集 10 类均有样本（最少 A3C=78，最多 A4C=4758）。
- 测试集来源分布：CAMUS 300 / EV9V 2541 / SegRWMA 231 / EchoNet-Dynamic 3831 / EchoNet-LVH 1029。
- 格式：每条样本含 `sample_id / source_dataset / input.image[1] / question / options(A-J) / option_order / target.answer / target.class_code` 等。
- `option_order` 所有样本均为 `["A"..."J"]`，但 `options` 内容逐样本确定性随机排列（seed=20261227），因此必须按样本自身 `options` 做字母→类别映射。
- 图像路径：`T1_MEDIA_ROOT + input.image[0]`，测试集 7932/7932、训练集 67767/67767、验证集 9534/9534 全部可访问，缺失 0。
- 数据自检（options/option_order 一致、target.class_code 合法、options[target.answer] 含 class_code）：0 错误。

### 1.3 模型核查（`/data/lvlm-checkpoints(shared)/qwen3-5-2B/`）

- 架构：`Qwen3_5ForConditionalGeneration`（`model_type=qwen3_5`），参数 2,274,069,824（约 2.27B），bf16，权重 `model.safetensors-00001-of-00001.safetensors`（4.5GB）。
- 文件完整：`config.json`、`tokenizer.json`、`tokenizer_config.json`、`chat_template.jinja`、`preprocessor_config.json`、`processor_config.json`（Qwen3VLProcessor）。
- 文本层 24 层（18 层 linear_attention + 6 层 full_attention），视觉塔 24 层。
- chat template 支持 `enable_thinking`；Baseline 与训练统一使用非 thinking 模式。

### 1.4 环境核查

| 用途 | 环境 | 关键版本 |
|---|---|---|
| 推理/评估 | `/data/pz/enter/envs/medreason-vllm`（沿用已有 vLLM 环境，补充安装 scikit-learn 1.9.1 / matplotlib 3.11.2 / pandas 3.1.2） | Python 3.11.18, torch 2.10.0+cu126, transformers 4.57.6, vllm 0.17.0 |
| 训练 | `/data/pz/enter/envs/llamafactory`（已有 LLaMAFactory 环境） | Python 3.11.17, torch 2.6.0+cu124, transformers 5.8.0, llamafactory 0.9.6.dev0（源码 `/data/pz/LLaMA-Factory`）, peft 0.18.1 |

- GPU：4 × NVIDIA RTX A6000 48GB；GPU 2/3 被其他进程占用（各 47GB），GPU 0/1 空闲（47.4GB），本阶段使用 GPU 0。
- 磁盘：`/data` 可用约 345GB；`/` 可用 18GB（输出全部放在 `/data` 下）。
- vLLM 0.17.0 支持架构列表包含 `Qwen3_5ForConditionalGeneration`；LLaMAFactory 0.9.6.dev0 内置 `qwen3_5` / `qwen3_5_nothink` 模板与 `qwen3_vl` 多模态插件，已核查模型模块结构。

---

## 2. 阶段二/三/四：Evaluate 模块与 Baseline 评估

### 2.1 模块实现（`evaluate/`）

- 推理：vLLM 离线批量推理（`LLM.chat` 多模态消息），输入 = 图像 + 固定 `question` + 按样本 `option_order` 列出的全部 `options`；不使用任何 `target` 字段；`enable_thinking=false`、`temperature=0`、`seed=0`、`max_tokens=64`、`batch_size=64`。
- 答案解析（`answer_parser.py`）：独立模块；支持显式答案（如「答案是 A」）与独立单字母；排除类别代码（A4C）与英文单词中的字母；多字母矛盾 / 非法字母 / 空输出 / 无法解析分别记为 `multiple_answers / invalid_answer / empty_output / parse_failure`，**绝不使用真实标签纠正**；解析失败以哨兵标签计入错误，指标分母始终为 7932。
- 指标（`metrics.py`）：`sklearn.metrics`，固定 10 类标签集合；主指标 Macro-F1，辅助 ACC / Weighted-F1 / Macro-Recall，另存逐类 P/R/F1/Support、混淆矩阵、来源分层指标（同时给出来源内实际类别口径与固定 10 类口径，并记录各类 support）。
- 结果保存：每次评估自动创建独立目录 `evaluate/results/<group>/<experiment_id>/`（已实测重复运行生成 `repeat_check` 与 `repeat_check_2`，不覆盖历史），保存 `config.yaml / environment.json / model_info.json / dataset_info.json / metrics.json / classification_report.json / predictions.jsonl / badcases.jsonl / badcase_summary.json / confusion_matrix.csv / confusion_matrix.png / per_class_metrics.csv / source_metrics.json / inference_summary.json / recompute_check.json / logs/evaluation.log`。
- Badcase 分析（`badcase.py`）：支持按真实类别、预测类别、数据来源、错误类型、真实→预测类别对筛选，导出人工复核 CSV，生成各类别错误数量与高频混淆类别对统计（已用真实结果验证）。
- 解耦：`run_evaluation.sh --config ... --model-path ... --experiment-group ... --experiment-name ...` 可评估任意模型；`--recompute-from <exp_dir>` 可从 `predictions.jsonl` 复算并校验指标一致性。

### 2.2 Baseline 真实评估结果

- 实验目录：`evaluate/results/baseline/20261227_150305_qwen3_5_2b_zeroshot/`
- 模型：原始 Qwen3.5-2B（无任何 SFT/LoRA 权重）
- 测试集：7932 条；总推理耗时 203.39s（约 39 样本/秒，单卡 A6000）
- 指标复算校验：`recompute_check.json → passed: true`（与 `classification_report.json` 逐类一致）

| 指标 | 数值 |
|---|---:|
| **Macro-F1（主指标）** | **0.057948** |
| Accuracy | 0.096445 |
| Weighted-F1 | 0.136852 |
| Macro-Recall | 0.103003 |
| Macro-Precision | 0.100603 |
| 正确数 / 总数 | 765 / 7932 |

解析统计：

| 项 | 数量 |
|---|---:|
| 总测试样本 | 7932 |
| 正常解析（合法预测） | 7731 |
| 解析失败 | 201 |
| — parse_failure（无选项字母，多为长解释文本） | 185 |
| — invalid_answer（字母不在候选范围） | 15 |
| — multiple_answers（多字母矛盾） | 1 |
| — empty_output | 0 |
| 解析成功但分类错误 | 6966 |

逐类别指标：

| 类别 | Precision | Recall | F1 | Support | 预测数 |
|---|---:|---:|---:|---:|---:|
| PLAX | 0.2241 | 0.0912 | 0.1296 | 1854 | 754 |
| PMPALA | 0.0243 | 0.0644 | 0.0353 | 264 | 700 |
| PSAX_MV | 0.0231 | 0.1200 | 0.0387 | 150 | 780 |
| PSAX_PM | 0.0212 | 0.1071 | 0.0353 | 168 | 851 |
| PSAX_APICAL | 0.0347 | 0.1296 | 0.0547 | 216 | 808 |
| A4C | 0.6082 | 0.0969 | 0.1672 | 4758 | 758 |
| A5C | 0.0203 | 0.1333 | 0.0352 | 120 | 789 |
| SC4C | 0.0176 | 0.1238 | 0.0309 | 105 | 737 |
| A2C | 0.0251 | 0.0868 | 0.0389 | 219 | 757 |
| A3C | 0.0075 | 0.0769 | 0.0137 | 78 | 797 |

来源分层指标（`source_metrics.json`）：

| 来源 | n | ACC | 来源内实际类别 Macro-F1 | 固定10类 Macro-F1 | 实际包含类别数 |
|---|---:|---:|---:|---:|---:|
| CAMUS | 300 | 0.1233 | 0.2029 | 0.0406 | 2 |
| EV9V | 2541 | 0.1023 | 0.1006 | 0.0805 | 8 |
| EchoNet-Dynamic | 3831 | 0.0950 | 0.1735 | 0.0174 | 1 |
| EchoNet-LVH | 1029 | 0.0855 | 0.1576 | 0.0158 | 1 |
| SegRWMA | 231 | 0.0693 | 0.1073 | 0.0322 | 3 |

> 来源内实际类别 Macro-F1 仅在来源实际出现的类别上平均（单类别来源退化为该类的 F1/ACC 量级），**不可与完整测试集 10 类 Macro-F1 直接比较**；表中同时给出固定 10 类口径。

Badcase 概览（`badcases.jsonl` 共 7167 条）：

- 错误类型：wrong_classification 6966、parse_failure 185、invalid_answer 15、multiple_answers 1、empty_output 0。
- 高频混淆对（真实→预测）：A4C→PSAX_PM 519、A4C→A3C 504、A4C→PSAX_APICAL 487、A4C→PMPALA 473、A4C→A2C 472、A4C→A5C 461、A4C→PLAX 460、A4C→PSAX_MV 458、A4C→SC4C 449、PLAX→A5C 200。
- 解析失败集中在 EchoNet-LVH（141 parse_failure + 11 invalid + 1 multiple）与 SegRWMA（44 parse_failure + 4 invalid）；原始输出多为带类别代码的长解释文本，未按要求输出选项字母。
- Baseline 预测类别分布接近均匀（各类 700–851），说明原始 Qwen3.5-2B 在该 10 类切面 MCQ 上基本处于随机猜测水平（ACC≈10%），A4C 高 precision 仅因支持数大。

---

## 3. 阶段五/六：Train 模块（LLaMAFactory SFT 训练体系）

### 3.1 模块实现（`train/`）

- `src/data_converter.py`：T1 JSONL → LLaMAFactory ShareGPT 多模态格式（`<image>` + 与 Evaluate 完全一致的提示词；assistant 标签为正确选项字母；图片保留原始相对路径由 `media_dir` 解析；显式禁止转换 `test.jsonl`）。
- `src/dataset_check.py`：逐样本校验转换前后数量、sample_id 顺序、图片引用与可访问性、assistant 标签、提示词内容、选项→类别映射；并检查转换目录中不存在 test。
- `config/sft_full.yaml`：全参数微调（视觉塔/projector/语言模型全部解冻），单卡 batch 2 × 梯度累积 8，lr 1e-5，cosine，warmup 0.05，bf16，梯度检查点，cutoff_len 2048，每 500 step 验证/保存，save_total_limit 3，load_best_model_at_end + eval_loss，overwrite_output_dir false（支持自动断点续训），seed 42。
- `config/sft_lora.yaml`：LoRA（r=16, alpha=32, dropout 0.05），`lora_target: all`（由 LLaMAFactory `find_all_linear_modules` 自动发现线性层），冻结视觉塔与 projector；batch 4 × 累积 4，lr 1e-4，其余同上。
- `src/train_launcher.py`：`--dry-run` 用 LLaMAFactory HfArgumentParser 校验配置可解析；启动前归档配置与环境快照（`experiments/archive/<run_id>/`）；日志落盘；训练后保存 `model_info.json`（含 trainer_state 摘要、最佳 checkpoint）；`--smoke` 极小规模冒烟；`--verify-reload` 校验保存后可重新加载并前向。
- `scripts/`：`validate_environment.sh`、`train_full.sh`、`train_lora.sh`、`merge_lora.sh`。
- `experiments/data/`：已转换 train 67767 / val 9534，`check_report.json → passed: true`（数量/图片/标签/提示词/映射错误均为 0，test 已排除）。

### 3.2 实际执行的验收测试

| 验收项 | 结果 | 证据 |
|---|---|---|
| LLaMAFactory 环境可用 | 通过 | `validate_environment.sh` 全流程 EXIT=0；llamafactory 0.9.6.dev0 |
| 模型架构受支持 | 通过 | AutoConfig/AutoProcessor 加载 `Qwen3_5Config` / `Qwen3VLProcessor`；模板 `qwen3_5_nothink` 存在 |
| 数据格式转换 | 通过 | 67767 / 9534 条，`check_report.json passed=true` |
| 图片引用可加载 | 通过 | 转换后 0 missing；dataset_check 0 error |
| 训练标签与原始一致 | 通过 | label_mismatch=0；assistant 内容与 `target.answer` 逐条一致 |
| Full SFT 配置解析 | 通过 | `--dry-run` PASS，全部必需字段被 LLaMAFactory 解析 |
| LoRA SFT 配置解析 | 通过 | `--dry-run` PASS；`lora_target=[all]` |
| LoRA 冒烟训练 + 保存 + 重载 | 通过 | 8 train / 4 val，2 step；train_loss 8.733，eval_loss 2.0928；trainable 16,819,200 / 2.23B（0.7542%）；adapter 保存后 PeftModel 重载并前向成功（logits [1,3,248320]） |
| Full SFT 冒烟训练 + 保存 + 重载 | 通过 | 8 train / 4 val，2 step；train_loss 7.807，eval_loss 1.6289；trainable 2,213,241,664（100%）；保存后 `Qwen3_5ForConditionalGeneration` 重载并前向成功（logits [1,3,248320]） |
| 冒烟模型可被 Evaluate 加载评估 | 通过 | Full 输出目录与 LoRA 合并目录均通过 `run_evaluation.sh --limit 4` 评估成功（`evaluate/results/smoke_verify/`） |
| LoRA 合并导出 | 通过 | `merge_lora.sh` 成功导出 4.4GB 合并模型并评估成功 |
| 正式训练 | **未启动（按要求）** | 仅冒烟，未执行正式 epoch 训练 |

LoRA 冒烟日志实际解析出的 target modules：`k_proj, in_proj_a, up_proj, o_proj, gate_proj, down_proj, in_proj_qkv, v_proj, q_proj, in_proj_z, out_proj, in_proj_b`（语言模型全部线性层，未包含视觉塔）。

冒烟产物：

- LoRA：`train/experiments/smoke/20261227_151100_smoke_lora/`（含 config_archive.yaml、experiment_info.json、train.log、model_info.json、reload_check.json、output/）
- Full：`train/experiments/smoke/20261227_151257_smoke_full/`（同上；output 约 34GB，含 checkpoint-2 与最终模型）
- 合并模型：`train/experiments/smoke/merged_lora_check/`

---

## 4. 验收清单对照

### Evaluate 验收（12 项）

| # | 项 | 状态 |
|---|---|---|
| 1 | 成功加载原始 Qwen3.5-2B | ✅ |
| 2 | 成功读取当前测试集 | ✅ |
| 3 | 成功读取图像 | ✅（7932/7932） |
| 4 | 完成多模态推理 | ✅（203s 全量） |
| 5 | 正确解析模型输出字母 | ✅（含解析失败分类与单测） |
| 6 | 按 option_order/options 映射类别 | ✅ |
| 7 | 计算全部指定指标 | ✅ |
| 8 | 保存全部预测结果 | ✅（predictions.jsonl 7932 条） |
| 9 | 保存全部 Badcase | ✅（badcases.jsonl 7167 条） |
| 10 | 按数据来源统计指标 | ✅（source_metrics.json） |
| 11 | 重复运行创建新实验目录 | ✅（repeat_check / repeat_check_2） |
| 12 | 从保存结果复算指标一致 | ✅（recompute_check passed=true） |

### Train 验收（9 项）

| # | 项 | 状态 |
|---|---|---|
| 1 | LLaMAFactory 环境可用 | ✅ |
| 2 | 模型架构受支持 | ✅ |
| 3 | 数据格式转换成功 | ✅ |
| 4 | 图片引用可正常加载 | ✅ |
| 5 | 训练数据标签与原始完全一致 | ✅ |
| 6 | Full SFT 配置可正确解析 | ✅ |
| 7 | LoRA SFT 配置可正确解析 | ✅ |
| 8 | 极小规模冒烟训练 + 保存 + 重新加载 | ✅（Full 与 LoRA 均完成） |
| 9 | 不启动正式训练 | ✅ |

---

## 5. 已完成 / 未验证 / 未完成 / 问题与限制

### 已完成并实际验证

- Evaluate 全模块与原始 Qwen3.5-2B 全量测试集评估（7932 条），全部结果文件、Badcase、混淆矩阵、来源分层、指标复算一致。
- Badcase 筛选/导出/统计 CLI 实测。
- Train 全模块：数据转换、转换校验、配置 dry-run、Full/LoRA 冒烟训练（2 step）、保存与重载、LoRA 合并、训练后模型通过 Evaluate 加载评估。
- 训练与评估解耦：Evaluate 通过 `--model-path` 加载 Full SFT 输出与 LoRA 合并模型均验证通过。

### 已完成但尚未实际验证

- 正式规模 Full/LoRA SFT 训练（epoch 级、checkpoint 轮转、最优 checkpoint 选择在长训练中的行为）。
- 断点续训（`overwrite_output_dir: false` 自动恢复逻辑已配置但未实测中断恢复）。
- LoRA `--lora-path` 直接推理路径（vLLM 0.17 兼容问题，见下）。

### 尚未完成

- 正式 SFT 训练与训练后模型在测试集上的完整评估（按要求本阶段不启动）。
- 人工复核 Badcase 的标注与错误归因。

### 当前发现的问题与限制

1. **Baseline 性能极低且预测近似均匀**：ACC 0.0964、Macro-F1 0.0579，各类预测数 700–851，接近 10 类随机猜测；说明原始 Qwen3.5-2B 在 T1 10 类切面 MCQ 上未建立有效视觉判别能力，可作为后续 SFT 对照基线。
2. **解析失败 201 条**：其中 185 条模型输出长段医学解释并只提及类别代码（如「A4C」）而未输出选项字母，按任务定义记为 parse_failure（不猜测纠正、不使用真实标签）；另有 15 条输出了 A–J 以外的字母。后续 SFT 需让模型直接输出单个选项字母。
3. **vLLM 0.17 直接加载 Qwen3.5 LoRA Adapter 失败**：在 `linear_attn` 相关模块激活 LoRA 时 `column_parallel_linear.set_lora` 报 `IndexError: list index out of range`（vLLM 对 Qwen3.5 仅部分支持语言模型 LoRA）。已验证的替代路径：`train/scripts/merge_lora.sh` 合并后按完整模型评估（成功）。Evaluate 保留 `--lora-path` 选项，但当前环境下不建议使用。
4. **Full SFT 冒烟输出较大**：单次 2-step 冒烟 output 约 34GB（含 checkpoint 与最终模型）；正式 Full SFT 需关注 `/data` 剩余空间（当前约 345GB），必要时调整 `save_total_limit` 或 `save_only_model`。
5. **transformers 5.8.0 提示 `warmup_ratio` 将被弃用**（仅警告，当前可正常解析）；后续升级 transformers 时需改为 `warmup_steps`。
6. **GPU 占用**：GPU 2/3 被其他进程占用，本阶段使用 GPU 0；多卡训练脚本未启用（单卡 48GB 足够 2B Full SFT）。
7. **代码版本追踪**：项目目录不是 git 仓库，无 git commit；已在每次评估的 `config.yaml` 与训练的 `experiment_info.json` 中记录 `evaluate/src`、`evaluate/config`、`train/src` 文件 sha256 与数据文件 sha256，保证可追溯。

---

## 6. 复现命令

```bash
cd /data/pz/CUU-Bench-Tasks

# Baseline 评估（全量，新建独立实验目录）
CUDA_VISIBLE_DEVICES=0 bash evaluate/scripts/run_baseline.sh

# 从结果复算校验
bash evaluate/scripts/run_evaluation.sh --recompute-from \
  evaluate/results/baseline/20261227_150305_qwen3_5_2b_zeroshot

# Badcase 分析示例
/data/pz/enter/envs/medreason-vllm/bin/python evaluate/src/badcase.py \
  --results-dir evaluate/results/baseline/20261227_150305_qwen3_5_2b_zeroshot \
  --pair "A4C->PSAX_PM" --export-csv /tmp/a4c_psaxpm.csv --summary

# 训练环境与数据校验（含转换、dataset_check、两份配置 dry-run）
bash train/scripts/validate_environment.sh

# 冒烟测试（极小规模，不启动正式训练）
CUDA_VISIBLE_DEVICES=0 bash train/scripts/train_lora.sh --smoke
CUDA_VISIBLE_DEVICES=0 bash train/scripts/train_full.sh --smoke

# 正式训练（本阶段未执行，需人工确认）
# CUDA_VISIBLE_DEVICES=0 bash train/scripts/train_lora.sh
# CUDA_VISIBLE_DEVICES=0 bash train/scripts/train_full.sh

# LoRA 合并与评估
bash train/scripts/merge_lora.sh --adapter-path <adapter_dir> --export-dir <merged_dir>
bash evaluate/scripts/run_evaluation.sh --config evaluate/config/baseline.yaml \
  --model-path <merged_dir> --experiment-group lora_sft --experiment-name <name>
```
