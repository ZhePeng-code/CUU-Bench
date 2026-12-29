# T1 Evaluate 模块

对 T1 标准切面识别（10 类闭集 MCQ，输出选项字母 A–J）执行可复现评估，支持任意模型路径 / LoRA Adapter 的对比实验。

## 环境

- Python 环境：`/data/pz/enter/envs/medreason-vllm`（vLLM 0.17.0 + transformers 4.57.6，原生支持 `Qwen3_5ForConditionalGeneration`）
- 推理框架：vLLM 离线批量推理（`LLM.chat` 多模态消息）

## 目录

```text
evaluate/
├── config/baseline.yaml      # Baseline 配置（路径、推理参数、提示词模板）
├── scripts/run_baseline.sh   # 原始 Baseline 一键评估
├── scripts/run_evaluation.sh # 通用评估入口（支持 --model-path / --lora-path / 实验分组）
├── src/
│   ├── data_loader.py        # 配置/测试集/标签体系/图片路径/提示词
│   ├── model_loader.py       # vLLM 引擎加载 + 环境/模型信息采集
│   ├── inference.py          # 批量多模态推理
│   ├── answer_parser.py      # 独立答案解析（选项提取 -> option_order/options 映射）
│   ├── metrics.py            # sklearn 固定 10 类标签口径指标 + 来源分层指标
│   ├── visualization.py      # 混淆矩阵 CSV/PNG、逐类别指标 CSV
│   ├── badcase.py            # Badcase 统计、筛选、CSV 导出（CLI）
│   └── evaluator.py          # 主入口（含 --recompute-from 一致性复算）
└── results/<group>/<experiment_id>/
```

## 评估口径（所有模型统一）

- 输入：样本图像 + 固定 `question` + 按样本自身 `option_order` 列出的完整 `options`（不使用任何 `target` 标签）。
- 解析：优先提取显式答案字母，其次独立单字母；仅接受当前样本候选范围内的唯一字母；多字母冲突/非法字母/空输出/无法解析均记为解析失败，不静默丢弃，以哨兵标签计入错误，指标分母始终为完整测试集样本数。
- 指标：`sklearn.metrics`，固定 `label_schema.json → class_codes_ordered` 10 类标签集合；主指标 Macro-F1，辅助 ACC / Weighted-F1 / Macro-Recall，另存逐类别 P/R/F1/Support 与混淆矩阵。
- 来源分层：`source_metrics.json` 同时给出「来源内实际类别」口径与「固定 10 类」口径，并记录各类 support，避免局部 Macro-F1 与整体混淆。

## 运行

```bash
# 原始 Qwen3.5-2B Baseline
bash evaluate/scripts/run_baseline.sh

# 冒烟（前 32 条，非正式结果）
bash evaluate/scripts/run_baseline.sh --limit 32 --experiment-name smoke --experiment-group smoke

# 评估 Full SFT 模型
bash evaluate/scripts/run_evaluation.sh --config evaluate/config/baseline.yaml \
  --model-path <full_sft_model_dir> --experiment-group full_sft --experiment-name <name>

# 评估 LoRA SFT：先合并 Adapter，再按完整模型评估
# （当前 vLLM 0.17 对 Qwen3.5 LoRA 的 linear_attn 模块适配不完整，--lora-path 直接推理会报
#  IndexError；已验证的推荐路径为 train/scripts/merge_lora.sh 合并后评估）
bash train/scripts/merge_lora.sh --adapter-path <adapter_dir> --export-dir <merged_dir>
bash evaluate/scripts/run_evaluation.sh --config evaluate/config/baseline.yaml \
  --model-path <merged_dir> --experiment-group lora_sft --experiment-name <name>

# 从保存的 predictions.jsonl 复算并校验指标一致性
bash evaluate/scripts/run_evaluation.sh --recompute-from evaluate/results/baseline/<experiment_id>
```

## 结果文件

`results/<group>/<experiment_id>/` 下自动保存：

| 文件 | 说明 |
|---|---|
| `config.yaml` | 配置快照、CLI 覆盖项、代码文件 sha256 |
| `environment.json` | Python/PyTorch/CUDA/vLLM/Transformers/LLaMAFactory 版本与 GPU 信息 |
| `model_info.json` | 模型路径、架构、参数规模、配置、文件清单 |
| `dataset_info.json` | 测试集数量、类别/来源分布、来源×类别、数据版本与 sha256、校验结果 |
| `metrics.json` | 总体指标 + 解析统计（原始浮点数） |
| `classification_report.json` | 逐类别 P/R/F1/Support |
| `predictions.jsonl` | 全部测试样本逐条预测（含原始输出、解析结果、耗时） |
| `badcases.jsonl` | 全部错误 + 解析失败样本 |
| `badcase_summary.json` | 各类别错误数、错误类型分布、高频混淆类别对 |
| `confusion_matrix.csv` / `.png` | 混淆矩阵原始数值与可视化 |
| `per_class_metrics.csv` | 逐类别指标表 |
| `source_metrics.json` | 按数据来源分层指标 |
| `inference_summary.json` | 推理耗时、解析统计、Badcase 统计 |
| `recompute_check.json` | 从 predictions.jsonl 复算指标的一致性校验 |
| `logs/evaluation.log` | 评估日志 |

## Badcase 分析工具

```bash
python evaluate/src/badcase.py --results-dir evaluate/results/baseline/<exp_id> \
  --true-class A2C --export-csv /tmp/a2c_badcases.csv
python evaluate/src/badcase.py --results-dir ... --source CAMUS --error-type parse_failure
python evaluate/src/badcase.py --results-dir ... --pair A2C->A4C --summary
```

支持筛选维度：真实类别、预测类别、数据来源、错误类型、真实→预测类别对；可导出人工复核 CSV。
Badcase 仅用于错误分析，不得用于训练、调参或修改测试集标签。
