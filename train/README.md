# T1 Train 模块（LLaMAFactory SFT 训练体系）

基于原始 Qwen3.5-2B（`/data/lvlm-checkpoints(shared)/qwen3-5-2B/`）的 SFT 训练体系，支持 Full SFT 与 LoRA SFT 两种方案。
本阶段只完成体系建设与冒烟测试，**不启动正式训练**。

## 环境

- Python 环境：`/data/pz/enter/envs/llamafactory`
- 框架：LLaMAFactory 0.9.6.dev0（源码 `/data/pz/LLaMA-Factory`，已 editable 安装）+ transformers 5.8.0 + torch 2.6.0
- 模型支持：`Qwen3_5ForConditionalGeneration`（已核查 AutoConfig / AutoProcessor / 模块结构）
- 模板：`qwen3_5_nothink`（对应原始 chat template 的 `enable_thinking=false`，与 Evaluate 推理一致）

## 目录

```text
train/
├── config/
│   ├── sft_full.yaml          # Full SFT 配置（全参数）
│   └── sft_lora.yaml          # LoRA SFT 配置（lora_target=all，自动发现线性层）
├── scripts/
│   ├── validate_environment.sh # 环境/模型/数据/转换/dry-run 全套校验
│   ├── train_full.sh          # Full SFT 启动（正式训练需人工确认后执行）
│   ├── train_lora.sh          # LoRA SFT 启动
│   └── merge_lora.sh          # LoRA Adapter 合并导出
├── src/
│   ├── data_converter.py      # T1 JSONL -> LLaMAFactory ShareGPT 多模态格式
│   ├── dataset_check.py       # 转换前后数量/图片/标签/选项映射一致性校验
│   ├── train_launcher.py      # 配置校验/归档/日志/启动/重载校验
│   └── experiment_utils.py    # 实验目录、环境快照、checkpoint 重载校验
└── experiments/
    ├── data/                  # 转换后的训练/验证数据（不含 test）
    ├── smoke/                 # 冒烟测试产物
    ├── archive/               # 每次启动的配置与环境归档
    ├── full_sft/              # Full SFT 输出（正式训练后生成）
    └── lora_sft/              # LoRA SFT 输出（正式训练后生成）
```

## 数据格式

转换脚本把每条样本转为 LLaMAFactory ShareGPT 多模态格式：

```json
{
  "sample_id": "T1_...",
  "messages": [
    {"role": "user", "content": "<image>请判断...\n\nA. 胸骨旁短轴...（PSAX_APICAL）\nB. ..."},
    {"role": "assistant", "content": "J"}
  ],
  "images": ["CAMUS/images/patient0027/patient0027_2CH_half_sequence/00003.png"]
}
```

- 用户提示词与 `evaluate/src/data_loader.py::build_prompt` 完全一致（固定 question + 按 `option_order` 列出全部选项）。
- 监督目标为正确选项字母 `target.answer`。
- 图片路径保留原始相对路径，由 `media_dir`（`derived_media/T1_VIEW_CLASSIFICATION`）解析。
- `test.jsonl` 被显式禁止转换，绝不参与训练/验证。

## 使用

```bash
# 1. 环境与数据校验（版本、模型文件、数据转换、dataset_check、两份配置 dry-run）
bash train/scripts/validate_environment.sh

# 2. 单独转换 / 校验数据
python train/src/data_converter.py --out-dir train/experiments/data
python train/src/dataset_check.py --converted-dir train/experiments/data

# 3. 配置解析校验（不加载模型、不训练）
python train/src/train_launcher.py --config train/config/sft_full.yaml --dry-run
python train/src/train_launcher.py --config train/config/sft_lora.yaml --dry-run

# 4. 冒烟测试（极小规模：8 train / 4 val，2 step，保存 + 重载校验；非正式训练）
bash train/scripts/train_lora.sh --smoke
bash train/scripts/train_full.sh --smoke

# 5. 正式训练（本阶段不执行；确认后手动运行）
bash train/scripts/train_lora.sh
bash train/scripts/train_full.sh

# 6. LoRA 合并导出
bash train/scripts/merge_lora.sh --adapter-path train/experiments/lora_sft/qwen3_5_2b_lora_sft \
  --export-dir train/experiments/lora_sft/qwen3_5_2b_lora_sft_merged

# 7. 训练后评估（Evaluate 与训练解耦，独立结果目录）
# Full SFT：直接评估输出目录
bash evaluate/scripts/run_evaluation.sh --config evaluate/config/baseline.yaml \
  --model-path train/experiments/full_sft/qwen3_5_2b_full_sft \
  --experiment-group full_sft --experiment-name qwen3_5_2b_full_sft
# LoRA SFT：先用 merge_lora.sh 合并，再评估合并模型
# （当前 vLLM 0.17 直接加载 Qwen3.5 LoRA Adapter 会在 linear_attn 模块报 IndexError，
#  已实测 merge_lora.sh + Evaluate 合并模型路径可用）
bash evaluate/scripts/run_evaluation.sh --config evaluate/config/baseline.yaml \
  --model-path train/experiments/lora_sft/qwen3_5_2b_lora_sft_merged \
  --experiment-group lora_sft --experiment-name qwen3_5_2b_lora_sft
```

## 训练特性

- 训练日志：`train/experiments/archive/<run_id>/train.log` 与 `trainer_log.jsonl`（LLaMAFactory 输出在 output_dir）
- 定期验证：`eval_strategy: steps` + `eval_steps`
- Checkpoint：`save_strategy: steps` + `save_steps` + `save_total_limit: 3`
- 中断恢复：`overwrite_output_dir: false`，LLaMAFactory 自动检测 output_dir 最近 checkpoint 续训；也可 `--set resume_from_checkpoint=<path>`
- 最优 Checkpoint：`load_best_model_at_end: true` + `metric_for_best_model: eval_loss`
- 配置归档：每次启动写入 `experiments/archive/<run_id>/{config_archive.yaml,experiment_info.json}`
- 训练后信息：`experiments/archive/<run_id>/model_info.json`（含 trainer_state 摘要与最佳 checkpoint）

## 参数设定依据（单卡 RTX A6000 48GB）

| 项 | Full SFT | LoRA SFT |
|---|---|---|
| 可训练参数 | 全部（含视觉塔/语言模型） | 语言模型线性层 LoRA（r=16, alpha=32） |
| 单卡 batch | 2 | 4 |
| 梯度累积 | 8（等效 batch 16） | 4（等效 batch 16） |
| 学习率 | 1e-5 | 1e-4 |
| cutoff_len | 2048 | 2048 |
| 精度 | bf16 | bf16 |
| 梯度检查点 | true | true |
| 验证/保存 | 每 500 step | 每 500 step |

`lora_target: all` 由 LLaMAFactory `find_all_linear_modules` 按实际模型结构自动发现；
`freeze_vision_tower: true` 时自动排除视觉塔 `visual.blocks.*` 与 projector `model.visual.merger`。
实际解析出的 target modules 在冒烟测试日志中打印（`Found linear modules: ...`）。
