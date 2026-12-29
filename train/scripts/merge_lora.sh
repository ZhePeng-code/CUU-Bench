#!/usr/bin/env bash
# 合并 LoRA Adapter 到原始 Baseline，导出可被 vLLM / Evaluate 直接加载的完整模型
# 用法:
#   bash train/scripts/merge_lora.sh \
#     --adapter-path train/experiments/lora_sft/qwen3_5_2b_lora_sft \
#     --export-dir train/experiments/lora_sft/qwen3_5_2b_lora_sft_merged
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/data/pz/enter/envs/llamafactory/bin/python}"
export PATH="$(dirname "${PYTHON_BIN}"):${PATH}"

ADAPTER_PATH="train/experiments/lora_sft_vision/qwen3_5_2b_lora_sft_vision"
EXPORT_DIR="train/experiments/lora_sft_vision/qwen3_5_2b_lora_sft_vision_merged"
BASE_MODEL="/data/lvlm-checkpoints(shared)/qwen3-5-2B"
TEMPLATE="qwen3_5_nothink"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --adapter-path) ADAPTER_PATH="$2"; shift 2;;
    --export-dir) EXPORT_DIR="$2"; shift 2;;
    --base-model) BASE_MODEL="$2"; shift 2;;
    --template) TEMPLATE="$2"; shift 2;;
    *) echo "未知参数: $1"; exit 1;;
  esac
done

cd "${PROJECT_ROOT}"
if [[ ! -f "${ADAPTER_PATH}/adapter_config.json" ]]; then
  echo "Adapter 不存在或未完成训练: ${ADAPTER_PATH}/adapter_config.json" >&2
  exit 1
fi

TMP_CFG="$(mktemp /tmp/merge_lora_XXXXXX.yaml)"
trap 'rm -f "${TMP_CFG}"' EXIT
cat > "${TMP_CFG}" <<EOF
model_name_or_path: "${BASE_MODEL}"
adapter_name_or_path: "${ADAPTER_PATH}"
template: ${TEMPLATE}
trust_remote_code: true
export_dir: "${EXPORT_DIR}"
export_size: 5
export_device: cpu
export_legacy_format: false
EOF

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
llamafactory-cli export "${TMP_CFG}"

if [[ ! -f "${EXPORT_DIR}/config.json" ]]; then
  echo "合并导出失败: ${EXPORT_DIR}/config.json 不存在" >&2
  exit 1
fi
echo "Merged model exported to: ${EXPORT_DIR}"
