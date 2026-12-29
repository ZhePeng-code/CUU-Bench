#!/usr/bin/env bash
# 评估 LoRA SFT（视觉塔 + projector LoRA）合并后的模型
# 直接运行: bash evaluate/scripts/run_eval_lora_sft_vision.sh
# 可选追加参数（如 --limit 32 / --recompute-from <dir>）会透传给 evaluator.py
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/data/pz/enter/envs/medreason-vllm/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn

MODEL_PATH="${PROJECT_ROOT}/train/experiments/lora_sft_vision/qwen3_5_2b_lora_sft_vision_merged"
EXPERIMENT_GROUP="lora_sft_vision"
EXPERIMENT_NAME="qwen3_5_2b_lora_sft_vision"

cd "${PROJECT_ROOT}"
exec "${PYTHON_BIN}" evaluate/src/evaluator.py \
  --config evaluate/config/baseline.yaml \
  --model-path "${MODEL_PATH}" \
  --experiment-group "${EXPERIMENT_GROUP}" \
  --experiment-name "${EXPERIMENT_NAME}" \
  "$@"
