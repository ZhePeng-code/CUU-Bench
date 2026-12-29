#!/usr/bin/env bash
# 训练环境与数据校验：版本检查 + 模型/数据完整性 + 数据转换与校验 + 两份配置 dry-run 解析
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/data/pz/enter/envs/llamafactory/bin/python}"
export PATH="$(dirname "${PYTHON_BIN}"):${PATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
MODEL_PATH="${MODEL_PATH:-/data/lvlm-checkpoints(shared)/qwen3-5-2B}"

cd "${PROJECT_ROOT}"

echo "================ 1. 环境版本 ================"
"${PYTHON_BIN}" - <<PY
import sys, torch, transformers, llamafactory, peft, accelerate, datasets
print("python:", sys.version.split()[0])
print("torch:", torch.__version__, "cuda:", torch.version.cuda, "cuda_available:", torch.cuda.is_available())
print("transformers:", transformers.__version__)
print("llamafactory:", getattr(llamafactory, "__version__", "?"))
print("peft:", peft.__version__)
print("accelerate:", accelerate.__version__)
print("datasets:", datasets.__version__)
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"gpu[{i}]: {p.name} {p.total_memory/1024**3:.1f}GB")
PY
llamafactory-cli version || true

echo "================ 2. 模型文件完整性 ================"
for f in config.json tokenizer.json tokenizer_config.json preprocessor_config.json chat_template.jinja; do
  test -f "${MODEL_PATH}/${f}" || { echo "MISSING: ${MODEL_PATH}/${f}"; exit 1; }
done
ls -lh "${MODEL_PATH}"/*.safetensors

echo "================ 3. 数据集完整性 ================"
for sp in train val test; do
  test -f "tasks/T1_VIEW_CLASSIFICATION/data/${sp}.jsonl" || { echo "MISSING: ${sp}.jsonl"; exit 1; }
  echo "${sp}.jsonl: $(wc -l < "tasks/T1_VIEW_CLASSIFICATION/data/${sp}.jsonl") lines"
done
test -f tasks/T1_VIEW_CLASSIFICATION/metadata/label_schema.json
test -f tasks/T1_VIEW_CLASSIFICATION/metadata/dataset_info.json
test -d derived_media/T1_VIEW_CLASSIFICATION

echo "================ 4. 数据转换与校验 ================"
"${PYTHON_BIN}" train/src/data_converter.py \
  --original-dir tasks/T1_VIEW_CLASSIFICATION/data \
  --label-schema tasks/T1_VIEW_CLASSIFICATION/metadata/label_schema.json \
  --out-dir train/experiments/data \
  --splits train,val > /dev/null
"${PYTHON_BIN}" train/src/dataset_check.py \
  --original-dir tasks/T1_VIEW_CLASSIFICATION/data \
  --converted-dir train/experiments/data \
  --media-root derived_media/T1_VIEW_CLASSIFICATION \
  --label-schema tasks/T1_VIEW_CLASSIFICATION/metadata/label_schema.json \
  --report train/experiments/data/check_report.json

echo "================ 5. 训练配置解析校验（dry-run） ================"
"${PYTHON_BIN}" train/src/train_launcher.py --config train/config/sft_full.yaml --dry-run
"${PYTHON_BIN}" train/src/train_launcher.py --config train/config/sft_lora.yaml --dry-run

echo "================ ALL CHECKS PASSED ================"
