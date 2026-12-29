#!/usr/bin/env bash
# 通用评估入口：通过参数传入任意模型路径 / LoRA Adapter / 实验分组，训练与评估解耦
#
# 用法示例:
#   # 原始 Baseline
#   bash evaluate/scripts/run_evaluation.sh --config evaluate/config/baseline.yaml
#   # Full SFT 模型
#   bash evaluate/scripts/run_evaluation.sh --config evaluate/config/baseline.yaml \
#       --model-path train/experiments/full_sft/merged --experiment-group full_sft --experiment-name full_sft_ep3
#   # LoRA SFT Adapter（vLLM LoRA 推理）
#   bash evaluate/scripts/run_evaluation.sh --config evaluate/config/baseline.yaml \
#       --model-path "/data/lvlm-checkpoints(shared)/qwen3-5-2B" \
#       --lora-path train/experiments/lora_sft/adapter --experiment-group lora_sft --experiment-name lora_sft_ep3
#   # 从已有结果复算校验
#   bash evaluate/scripts/run_evaluation.sh --recompute-from evaluate/results/baseline/<exp_id>
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/data/pz/enter/envs/medreason-vllm/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn

cd "${PROJECT_ROOT}"
exec "${PYTHON_BIN}" evaluate/src/evaluator.py "$@"
