#!/usr/bin/env bash
# 运行原始 Qwen3.5-2B Baseline 全量评估
# 用法: bash evaluate/scripts/run_baseline.sh [额外 evaluator.py 参数...]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/data/pz/enter/envs/medreason-vllm/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn

cd "${PROJECT_ROOT}"
exec "${PYTHON_BIN}" evaluate/src/evaluator.py \
  --config evaluate/config/baseline.yaml \
  "$@"
