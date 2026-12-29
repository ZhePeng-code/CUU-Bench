#!/usr/bin/env bash
# 启动 Full SFT（正式训练前请先完成 evaluate Baseline 与 validate_environment.sh）
# 用法: bash train/scripts/train_full.sh [--set key=value ...] [--smoke]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/data/pz/enter/envs/llamafactory/bin/python}"
export PATH="$(dirname "${PYTHON_BIN}"):${PATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

cd "${PROJECT_ROOT}"
exec "${PYTHON_BIN}" train/src/train_launcher.py --config train/config/sft_full.yaml "$@"
