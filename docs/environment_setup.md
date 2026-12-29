# CUU-Bench 运行环境审计与复现文档

## 1. 文档说明与适用范围

- **审计对象**：CUU-Bench 项目第一台训练服务器（主机名 `enine-server`）的实际运行环境。
- **审计时间**：2026-12-29。
- **审计原则**：所有版本号均来自当前服务器实测（命令输出、`pip freeze`、`conda list`、运行时 `import`），不根据经验推测；无法确认的信息明确标注为「待第二台服务器核验」。
- **目标**：指导第二台 Linux GPU 服务器（CUDA 环境支持到 12.4）通过 Git Clone/Pull 获取代码、通过 Xftp 迁移模型/数据/Checkpoint，并复现相同训练与评估环境。
- **重要结论（先看这里）**：
  1. 项目**不是单一虚拟环境**：训练使用 `llamafactory` 环境（Python 3.11.17，PyTorch 2.6.0+cu124）；推理/评估使用 `medreason-vllm` 环境（Python 3.11.18，PyTorch 2.10.0+cu126，vLLM 0.17.0）。两者依赖存在冲突（torch、transformers、numpy 版本不同），**不能合并到同一个环境**。
  2. 当前 shell 默认激活的是 conda `base`（`/data/pz/enter`，Python 3.14.7），**项目并不使用 base**；项目脚本通过绝对路径 `PYTHON_BIN` 直接调用上述两个环境。
  3. 第一台服务器 `nvidia-smi` 显示 CUDA Version 12.6，这是 **NVIDIA Driver 支持的最高 CUDA Runtime 版本**（Driver 560.35.03），不是 CUDA Toolkit 版本；系统安装的 CUDA Toolkit 为 12.6/12.3/11.8，而 `PATH` 中默认 `nvcc` 为 12.4.131；PyTorch 实际使用的 CUDA Runtime 分别是 12.4（训练）和 12.6（评估）。
  4. 第二台服务器 CUDA 12.4 环境：**训练环境可直接复用（前提：驱动 ≥ 550.54.14 且 GPU 架构受 cu124 支持）**；**评估环境存在较高兼容性风险**，因为其 PyTorch 2.10.0+cu126 需要驱动 ≥ 560.28.03，需在第二台服务器核验驱动版本或调整 vLLM/PyTorch 组合（详见第 8 节）。
- **执行约束**：本次仅做环境审计与文档生成，未升级/降级/卸载/重装任何软件包，未修改训练代码或训练任务，未停止任何进程，未输出任何密钥/Token/密码。
- **相关文件**：
  - 根目录 `environment.yml`：训练环境 `llamafactory` 的 Conda 复现文件。
  - 根目录 `requirements.txt`：训练环境 `llamafactory` 的 pip 锁定依赖。
  - 本文档附录 A：评估环境 `medreason-vllm` 的完整 pip 依赖列表（单独环境使用）。

---

## 2. 第一台服务器硬件及系统环境

| 项目 | 实测值 | 备注 / 采集命令 |
|---|---|---|
| 主机名 | `enine-server` | `hostname` |
| Linux 发行版 | Ubuntu 22.04.5 LTS (Jammy Jellyfish) | `/etc/os-release` |
| Linux Kernel | `6.8.0-138-generic` | `uname -r` |
| 架构 | x86_64 | `uname -m` |
| glibc | 2.35 | `platform`（评估 environment.json） |
| CPU | Intel(R) Xeon(R) Gold 6330 CPU @ 2.00GHz | `lscpu` |
| CPU 拓扑 | 2 sockets × 28 cores/socket = 56 物理核心，112 线程（2 threads/core） | `lscpu` |
| 内存 | 503 GiB（`free -h` total；可用约 441 GiB） | `free -h` |
| Swap | 30 GiB | `free -h` |
| GPU 型号与数量 | 4 × NVIDIA RTX A6000 | `nvidia-smi` |
| 单卡显存 | 49140 MiB（约 47.4 GiB，PyTorch 报告） | `nvidia-smi` / `torch.cuda.get_device_properties` |
| GPU 计算能力 | 8.6（Ampere） | `torch.cuda.get_device_properties(i).major/minor` |
| NVIDIA Driver | 560.35.03 | `nvidia-smi` |
| `nvidia-smi` 显示 CUDA Version | 12.6（Driver 支持的最高 CUDA Runtime） | `nvidia-smi` |
| 系统 CUDA Toolkit | `/usr/local/cuda -> /usr/local/cuda-12.6`（nvcc 12.6.68）；另有 `/usr/local/cuda-12.3`（nvcc 12.3.107）、`/usr/local/cuda-11.8`（nvcc 11.8.89） | `ls -l /usr/local/cuda*`、各目录 `bin/nvcc --version` |
| 默认 `PATH` 中的 `nvcc` | `/data/pz/enter/bin/nvcc`，release 12.4，V12.4.131（conda base 安装） | `which nvcc`、`nvcc --version` |
| 系统 cuDNN | 仅 `/usr/local/cuda-11.8` 下存在 libcudnn 8.7.0；12.x 系统目录未发现系统级 cuDNN | `find /usr -name "libcudnn.so*"` |
| cuDNN（PyTorch 实际使用） | 训练环境 9.1.0.70（`torch.backends.cudnn.version() == 90100`）；评估环境 9.10.2.21（`== 91002`） | 均来自 pip 包 `nvidia-cudnn-cu12` |
| GCC | gcc (Ubuntu 11.4.0-1ubuntu1~22.04.5) 11.4.0 | `gcc --version` |
| 磁盘 `/data` | 15T 总容量，审计时剩余约 118G（使用率 100%） | `df -h /data` |

**明确区分三个“CUDA 版本”**：

1. **NVIDIA Driver 支持的 CUDA 版本**：`nvidia-smi` 右上角 `CUDA Version: 12.6`，取决于驱动 560.35.03；表示驱动最高可运行 CUDA 12.6 Runtime 的程序。
2. **CUDA Toolkit 版本**：系统 `/usr/local/cuda` 为 12.6.68（另有 12.3、11.8），但 `PATH` 中 `nvcc` 实际为 12.4.131（conda base）。两者都不直接决定 PyTorch 运行时版本。
3. **PyTorch 实际使用的 CUDA Runtime 版本**：`torch.version.cuda`。训练环境为 **12.4**（`torch 2.6.0+cu124`）；评估环境为 **12.6**（`torch 2.10.0+cu126`）。PyTorch pip wheel 自带 `nvidia-cuda-runtime-cu12` 等运行时库，不依赖系统 CUDA Toolkit。

**审计时进程状态**：`ps` 未发现属于用户 `pz` 的 CUU-Bench 训练/评估进程；GPU 上运行的是其他用户的作业（与本项目无关）。本次审计未停止任何进程。

---

## 3. Conda 与 Python 环境

### 3.1 Conda 本身

| 项目 | 实测值 |
|---|---|
| Conda 路径 | `/data/pz/enter/bin/conda` |
| Conda 版本 | `conda 26.9.1` |
| Conda base 环境 | `/data/pz/enter`，Python 3.14.7（**项目不使用**） |
| 备注 | 执行 conda 命令时会打印 `conda-anaconda-tos` / `conda-anaconda-telemetry` entry point 加载告警，但命令可正常执行 |

### 3.2 项目使用的两个独立环境

| 项目 | 训练环境 `llamafactory` | 推理/评估环境 `medreason-vllm` |
|---|---|---|
| 环境路径（第一台服务器） | `/data/pz/enter/envs/llamafactory` | `/data/pz/enter/envs/medreason-vllm` |
| Python 版本 | 3.11.17 | 3.11.18 |
| pip 版本 | 26.2.1 | 26.2.2 |
| 环境体积 | 约 9.1 GB | 约 12 GB |
| 用途 | LLaMA-Factory SFT 训练（LoRA / Full）、数据转换、LoRA 合并导出 | vLLM 离线多模态推理、T1 评估与指标计算 |
| 入口脚本 | `train/scripts/train_lora.sh`、`train_full.sh`、`validate_environment.sh`、`merge_lora.sh` | `evaluate/scripts/run_baseline.sh`、`run_evaluation.sh`、`run_eval_lora_sft_vision.sh` |
| 脚本中的默认 `PYTHON_BIN` | `/data/pz/enter/envs/llamafactory/bin/python` | `/data/pz/enter/envs/medreason-vllm/bin/python` |
| 是否包含 LLaMA-Factory | 是（0.9.6.dev0，editable 安装） | 否 |
| 是否包含 vLLM | 否 | 是（0.17.0） |
| 是否包含 scikit-learn | 否 | 是（1.9.1） |
| 是否包含 peft/datasets | 是（peft 0.18.1 / datasets 4.0.0） | 否 |

> 注：`medreason-vllm` 的 `conda-meta/history` 显示该环境最早于 2026-11-28 以 `python=3.10` 创建，但当前实际解释器为 Python 3.11.18；本文档以实际运行版本为准。

### 3.3 依赖文件

- 训练环境完整 conda 依赖与 pip 依赖已导出至：
  - `environment.yml`（31 个 conda 包 + 149 个 pip 包，全部带精确版本）
  - `requirements.txt`（训练环境 pip 包，全部带精确版本；`--extra-index-url https://download.pytorch.org/whl/cu124` 用于 `torch 2.6.0+cu124`）
- 评估环境 `medreason-vllm` 的完整 pip 依赖见本文档**附录 A**；其 conda 层仅包含 python/pip 及基础库（conda 包列表可在第二台服务器用 `conda list -n medreason-vllm` 核对）。

---

## 4. PyTorch 与 CUDA 环境

### 4.1 运行时实测对比

| 项目 | 训练环境 `llamafactory` | 评估环境 `medreason-vllm` |
|---|---|---|
| PyTorch | `2.6.0+cu124` | `2.10.0+cu126` |
| `torch.version.cuda` | `12.4` | `12.6` |
| `torch.backends.cudnn.version()` | `90100`（cuDNN 9.1.0.70） | `91002`（cuDNN 9.10.2.21） |
| `torch.cuda.is_available()` | `True` | `True` |
| `torch.cuda.device_count()` | 4 | 4 |
| GPU 型号 | NVIDIA RTX A6000（sm_86，47.4 GB） | 同左 |
| CUDA 算子自检 | matmul、bf16 conv2d 均正常 | matmul 正常 |
| torchvision | `0.21.0+cu124` | `0.25.0+cu126` |
| torchaudio | `2.6.0+cu124` | `2.10.0+cu126` |
| Triton | `3.2.0`（wheel 内置 `ptxas`） | `3.6.0`（wheel 内置 `ptxas` / `ptxas-blackwell`） |
| FlashAttention (`flash-attn`) | 未安装 | 未安装 |
| xformers | 未安装 | 未安装 |
| DeepSpeed | 未安装 | 未安装 |
| bitsandbytes | 未安装 | 未安装 |
| nvidia-cuda-runtime-cu12 | `12.4.127` | `12.6.77` |
| nvidia-cublas-cu12 | `12.4.5.8` | `12.6.4.1` |
| nvidia-nccl-cu12 | `2.21.5` | `2.27.5` |
| transformers | `5.8.0` | `4.57.6` |
| tokenizers | `0.22.2` | `0.22.2` |
| peft | `0.18.1` | 未安装 |
| accelerate | `1.11.0` | `1.16.0` |
| datasets | `4.0.0` | 未安装 |
| vLLM | 未安装 | `0.17.0` |
| LLaMA-Factory | `0.9.6.dev0` | 未安装 |
| scikit-learn | 未安装 | `1.9.1` |
| numpy | `2.4.6` | `2.2.6` |
| Pillow | `11.3.0` | `13.0.0` |
| matplotlib | `3.11.2` | `3.11.2` |
| pandas | `2.3.3` | `3.1.2` |
| PyYAML | `6.0.3` | `6.0.4` |
| safetensors | `0.8.0` | `0.8.0` |
| opencv-python-headless | 未安装 | `5.1.0.95` |
| pydicom | 未安装 | 未安装 |

### 4.2 关键版本约束与兼容性关系

- **PyTorch 与 Triton 绑定**：训练环境 `torch 2.6.0+cu124` 对应 `triton 3.2.0`；评估环境 `torch 2.10.0+cu126` 对应 `triton 3.6.0`。两者不可混用。
- **PyTorch 与 CUDA 运行时**：`+cu124` / `+cu126` 为 PyTorch 官方 CUDA 专用 wheel，运行时库通过 `nvidia-*-cu12` pip 包随环境提供，不依赖系统 `/usr/local/cuda`。
- **cuDNN**：`nvidia-cudnn-cu12` 随环境提供（训练 9.1.0.70，评估 9.10.2.21）；系统 `/usr/local/cuda-11.8` 下的 cuDNN 8.7.0 未被这两个环境使用。
- **Transformers 与模型**：Qwen3.5-2B 模型 `config.json` 为 `Qwen3_5ForConditionalGeneration`（`model_type: qwen3_5`）。训练依赖 `transformers 5.8.0` 原生支持；评估依赖 `vLLM 0.17.0` + `transformers 4.57.6` 原生支持。版本差异很大，**严禁把训练环境与评估环境合并**。
- **LLaMA-Factory 与 PEFT/Accelerate/Datasets**：`llamafactory 0.9.6.dev0` 使用 `peft 0.18.1`、`accelerate 1.11.0`、`datasets 4.0.0`、`transformers 5.8.0`；评估环境不安装这些包。
- **额外观察（训练环境）**：`pip freeze` 中同时存在 `cuda-toolkit==13.0.3.0`、`cuda-bindings==13.4.3` 及 `nvidia-*-cu13` 系列包（如 `nvidia-cublas==13.1.1.3`）。`pip show` 显示 `cuda-toolkit` 无依赖方，`torch 2.6.0+cu124` 实际链接的是 `nvidia-*-cu12`（12.4）系列；这些 cu13 包当前未被 PyTorch 使用，但为保持与第一台环境一致，已如实保留在 `requirements.txt` 中。
- **FlashAttention / xformers / DeepSpeed / bitsandbytes**：均未安装，项目当前也不依赖它们；LLaMA-Factory 默认使用 PyTorch SDPA/eager 注意力，评估使用 vLLM 自带注意力后端。因此不存在需要源码编译的 CUDA 扩展。

---

## 5. 项目依赖清单

### 5.1 代码实际 import 审计

对 `train/`、`evaluate/`、`scripts/`、`test/` 的源码逐文件检查 import：

| 模块 | 实际使用的第三方依赖 | 运行环境 |
|---|---|---|
| `train/src/data_converter.py`、`dataset_check.py`、`train_launcher.py`、`experiment_utils.py`、`plot_training_curve.py` | 标准库、`PyYAML`、`matplotlib`；函数内动态 import `torch`、`transformers`、`peft`、`llamafactory` | `llamafactory` |
| `train/scripts/*.sh` | 调用 `llamafactory-cli`（由 LLaMA-Factory 提供）、`python` | `llamafactory` |
| `evaluate/src/evaluator.py`、`data_loader.py`、`answer_parser.py`、`badcase.py`、`inference.py`、`model_loader.py` | 标准库、`PyYAML`、`numpy`、`scikit-learn`、`matplotlib`、`torch`、`safetensors`、`vllm` | `medreason-vllm` |
| `evaluate/src/visualization.py` | `matplotlib`、`numpy` | `medreason-vllm` |
| `scripts/`（数据构建脚本） | 标准库、`numpy`、`PyYAML`、`Pillow` | 无严格环境要求（训练或评估环境均具备） |
| `test/test_qwen_vl.py` | `transformers.Qwen3VLForConditionalGeneration`、`qwen_vl_utils.process_vision_info` | 辅助测试脚本；`qwen-vl-utils` **未安装**，不参与训练/评估主流程 |

### 5.2 项目专用依赖分类

| 类别 | 依赖 | 所在环境 | 说明 |
|---|---|---|---|
| 训练框架 | LLaMA-Factory 0.9.6.dev0 | `llamafactory` | 源码 `/data/pz/LLaMA-Factory`，git remote `https://github.com/hiyouga/LLaMA-Factory.git`，commit `ce9dc9e072f80fa3abe0989d4ab90da25f083438`（2026-09-28），editable 安装 |
| Qwen3.5-VL 支持（训练） | transformers 5.8.0、tokenizers 0.22.2、safetensors 0.8.0 | `llamafactory` | 原生识别 `Qwen3_5ForConditionalGeneration`；模板 `qwen3_5_nothink` 存在于 LLaMA-Factory `src/llamafactory/data/template.py` |
| Qwen3.5-VL 支持（推理） | vLLM 0.17.0、transformers 4.57.6、tokenizers 0.22.2 | `medreason-vllm` | vLLM 离线 `LLM.chat` 多模态推理 |
| LoRA 微调 | peft 0.18.1、accelerate 1.11.0 | `llamafactory` | `lora_target: all` 自动发现线性层；支持 LoRA 合并导出 |
| 全量微调 | torch 2.6.0+cu124、transformers 5.8.0、accelerate 1.11.0 | `llamafactory` | 无需 DeepSpeed/FSDP（未安装） |
| 混合精度 | torch bf16 | 两个环境 | 训练配置 `bf16: true, fp16: false`；评估 `dtype: bfloat16` |
| 图像处理 | Pillow（训练 11.3.0 / 评估 13.0.0）、opencv-python-headless 5.1.0.95（评估） | 两个环境 | 数据已转为 PNG，不直接读取 DICOM |
| DICOM 处理 | 无（pydicom 未安装） | — | 当前 T1 流程使用 `derived_media/T1_VIEW_CLASSIFICATION` 下 PNG 图像，无需 DICOM 库 |
| 评估指标 | scikit-learn 1.9.1、numpy 2.2.6、matplotlib 3.11.2 | `medreason-vllm` | 固定 10 类标签口径，Macro-F1 等 |
| 配置/工具 | PyYAML、pandas、tqdm、rich | 两个环境（版本略有差异） | — |
| 视频处理 | av 16.0.0（训练环境，LLaMA-Factory 依赖） | `llamafactory` | 当前 T1 仅图像，视频参数未实际使用 |

---

## 6. LLaMA-Factory 与 Qwen3.5-VL 环境

### 6.1 LLaMA-Factory

| 项目 | 实测值 |
|---|---|
| 版本 | `0.9.6.dev0`（`src/llamafactory/extras/env.py` 中 `VERSION`） |
| 安装方式 | editable 安装（`dist-info/direct_url.json`: `{"dir_info": {"editable": true}, "url": "file:///data/pz/LLaMA-Factory"}`） |
| 源码路径（第一台） | `/data/pz/LLaMA-Factory` |
| Git remote | `https://github.com/hiyouga/LLaMA-Factory.git` |
| Git commit | `ce9dc9e072f80fa3abe0989d4ab90da25f083438`（2026-09-28 17:10:59 +0800） |
| 最近提交 | `[docker] add Ascend 950PR&950DT images (#10851)` |
| CLI | `llamafactory-cli`（位于 `llamafactory` 环境 `bin/`） |
| Qwen3.5 模板 | `qwen3_5_nothink`（对应 `enable_thinking=false`，与评估提示一致） |
| 训练入口 | `train/src/train_launcher.py` 调用 `llamafactory` / `transformers.HfArgumentParser` |

### 6.2 Qwen3.5-2B 模型

| 项目 | 实测值 |
|---|---|
| 模型路径（第一台） | `/data/lvlm-checkpoints(shared)/qwen3-5-2B`（路径含括号，shell 中必须加引号） |
| 架构 | `Qwen3_5ForConditionalGeneration`（`model_type: qwen3_5`） |
| 文本结构 | 24 层，linear_attention 与 full_attention 混合（`full_attention_interval: 4`） |
| 精度 | bfloat16（config `dtype: bfloat16`） |
| 权重文件 | `model.safetensors-00001-of-00001.safetensors`，约 4.5 GB |
| 其他文件 | `config.json`、`tokenizer.json`、`tokenizer_config.json`、`preprocessor_config.json`、`chat_template.jinja`、`video_preprocessor_config.json` |
| 加载配置 | 训练/评估均 `trust_remote_code: true`（模型目录无自定义 `.py` 文件，由 transformers/vLLM 原生实现） |
| 模板 | `qwen3_5_nothink` |

> 模型权重不在 Git 仓库中（`.gitignore` 忽略 `*.safetensors`、`*.bin`、`*.pt` 等），需通过 Xftp 迁移或单独下载。

---

## 7. 训练和评估环境

### 7.1 训练配置（`train/config/`）

| 配置项 | `sft_lora.yaml`（当前使用） | `sft_full.yaml` |
|---|---|---|
| 模型 | `/data/lvlm-checkpoints(shared)/qwen3-5-2B` | 同左 |
| `trust_remote_code` | `true` | `true` |
| `image_max_pixels` / `video_max_pixels` | 262144 / 16384 | 同左 |
| `stage` / `finetuning_type` | `sft` / `lora` | `sft` / `full` |
| LoRA 参数 | `lora_rank: 16`、`lora_alpha: 32`、`lora_dropout: 0.05`、`lora_target: all` | — |
| 冻结策略 | `freeze_vision_tower: false`、`freeze_multi_modal_projector: false`、`freeze_language_model: true`（视觉塔+projector+LoRA 可训练） | 全部 `false`（全参数训练） |
| 数据集目录 / 媒体目录 | `train/experiments/data` / `derived_media/T1_VIEW_CLASSIFICATION` | 同左 |
| 数据集 | `t1_view_train` / `eval_dataset: t1_view_val` | 同左 |
| 模板 / 序列长度 | `qwen3_5_nothink` / `cutoff_len: 2048` | 同左 |
| 输出目录 | `train/experiments/lora_sft_vision/qwen3_5_2b_lora_sft_vision` | `train/experiments/full_sft/qwen3_5_2b_full_sft` |
| 单卡 batch / 梯度累积 | 8 / 2（等效 16） | 4 / 4（等效 16） |
| 学习率 / epoch | 1.0e-4 / 3 | 1.0e-5 / 1 |
| 精度 | `bf16: true`、`fp16: false` | 同左 |
| 梯度检查点 | `true` | `true` |
| 保存/验证 | `save_steps: 2000`、`save_total_limit: 10`、`eval_steps: 500` | 同左 |
| `load_best_model_at_end` | `true`（`metric_for_best_model: eval_loss`，`greater_is_better: false`） | `false` |
| `resume_from_checkpoint` | `null`（首次训练无 checkpoint） | `true`（**首次训练前必须改为 `null`**，否则无 checkpoint 会报错） |
| `overwrite_output_dir` | `false` | `false` |
| `report_to` / `seed` | `none` / 42 | 同左 |

- **GPU 启动方式**：`train/scripts/train_lora.sh` / `train_full.sh` 默认 `CUDA_VISIBLE_DEVICES=0`（单卡启动），可通过环境变量覆盖；无 `torchrun`、无 DeepSpeed、无 FSDP 配置（相关包也未安装）。
- **Checkpoint 保存与恢复**：保存到各自 `output_dir`，`save_total_limit: 10`，`overwrite_output_dir: false`；LLaMA-Factory 在 `output_dir` 存在 checkpoint 时自动续训，也可通过 `--set resume_from_checkpoint=<path>` 指定；`load_best_model_at_end: true` 时训练结束会加载最佳 checkpoint。
- **LoRA 合并导出**：`bash train/scripts/merge_lora.sh --adapter-path ... --export-dir ...`，调用 `llamafactory-cli export`（`export_size: 5`、`export_device: cpu`、`export_legacy_format: false`）；默认基座模型 `/data/lvlm-checkpoints(shared)/qwen3-5-2B`、模板 `qwen3_5_nothink`。
- **训练产物现状（第一台）**：`train/experiments/` 约 44 GB；已存在 `lora_sft/qwen3_5_2b_lora_sft`（checkpoint 至 12000）、`lora_sft_vision/qwen3_5_2b_lora_sft_vision`（checkpoint 至 12708 及 `..._merged`）、`smoke/`、`archive/` 等；这些目录被 `.gitignore` 忽略，不在 Git 仓库中。

### 7.2 评估/推理配置（`evaluate/config/baseline.yaml`）

| 配置项 | 值 |
|---|---|
| 推理后端 | `vllm`（离线批量推理 `LLM.chat`） |
| 模型路径 | `/data/lvlm-checkpoints(shared)/qwen3-5-2B` |
| LoRA 路径 | `null`（原始 Baseline）；LoRA 需先合并再评估 |
| dtype | `bfloat16` |
| `tensor_parallel_size` | 1 |
| `gpu_memory_utilization` | 0.75 |
| `max_model_len` | 8192 |
| `max_tokens` | 64 |
| `temperature` / `top_p` / `seed` | 0.0 / 1.0 / 0 |
| `batch_size` | 64 |
| `enable_thinking` | `false` |
| `allowed_local_media_path` | `/` |
| 启动方式 | `CUDA_VISIBLE_DEVICES=0`（`run_eval_lora_sft_vision.sh` 默认用 `3`），`VLLM_WORKER_MULTIPROC_METHOD=spawn` |
| 结果目录 | `evaluate/results/<group>/<experiment_id>/`（自动时间戳，不覆盖历史） |
| 已知限制 | vLLM 0.17 直接加载 Qwen3.5 LoRA Adapter 会在 `linear_attn` 模块触发 `IndexError`，必须先用 `merge_lora.sh` 合并后评估 |
| 环境依赖 | `yaml`、`numpy`、`scikit-learn`、`matplotlib`、`torch`、`safetensors`、`vllm`（均在 `medreason-vllm`） |

### 7.3 硬编码路径清单（第二台服务器需注意）

以下路径写死在脚本/配置中，第二台服务器若路径不同，需通过环境变量/命令行参数覆盖，或创建同名路径/软链接：

| 位置 | 硬编码内容 | 覆盖方式 |
|---|---|---|
| `train/scripts/*.sh`、`evaluate/scripts/*.sh` | `PYTHON_BIN` 默认 `/data/pz/enter/envs/.../bin/python` | 导出环境变量 `PYTHON_BIN` |
| `train/config/sft_lora.yaml`、`sft_full.yaml` | `model_name_or_path: "/data/lvlm-checkpoints(shared)/qwen3-5-2B"` | 启动时 `--set model_name_or_path=<新路径>`（`train_launcher.py` 支持），或修改 YAML |
| `train/scripts/merge_lora.sh` | `BASE_MODEL="/data/lvlm-checkpoints(shared)/qwen3-5-2B"` | 传 `--base-model <新路径>` |
| `train/scripts/validate_environment.sh` | `MODEL_PATH` 默认同上 | 导出 `MODEL_PATH` |
| `evaluate/config/baseline.yaml` | `model_path: "/data/lvlm-checkpoints(shared)/qwen3-5-2B"` | `--model-path <新路径>` |
| `configs/data_roots.yaml`（linux profile） | `TASK_PROJECT_ROOT: /data/pz/CUU-Bench-Tasks`、`T1_MEDIA_ROOT: /data/pz/CUU-Bench-Tasks/derived_media/T1_VIEW_CLASSIFICATION`、`PUBLIC_DATA_ROOT: /data/pz/CUU-Bench` | 修改 `configs/data_roots.yaml` 的 `linux` 段，或将项目放在相同路径 |
| `evaluate/scripts/run_eval_lora_sft_vision.sh` | `MODEL_PATH="${PROJECT_ROOT}/train/experiments/lora_sft_vision/qwen3_5_2b_lora_sft_vision_merged"` | 相对项目根目录，克隆位置变化不影响 |

---

## 8. 第二台服务器 CUDA 12.4 兼容性分析

### 8.1 判断依据

- 第一台服务器：Driver 560.35.03 → 最高支持 CUDA 12.6；系统 Toolkit 12.6/12.3/11.8，PATH 中 nvcc 12.4；PyTorch 运行时分别为 cu124（训练）和 cu126（评估）。
- 第二台服务器：已知“CUDA 环境支持到 12.4”，即 NVIDIA Driver 最高支持 CUDA 12.4 Runtime。按 NVIDIA 官方 CUDA 最低驱动要求（Linux）：
  - CUDA 12.4 Runtime 最低驱动：**550.54.14**
  - CUDA 12.6 Runtime 最低驱动：**560.28.03**
- **关键点**：PyTorch/vLLM 的 pip wheel 自带 CUDA Runtime 库，**系统 CUDA Toolkit 版本（12.4）本身不是运行时限制**；真正的限制是 **NVIDIA Driver 版本**是否满足 wheel 所带 CUDA Runtime 的最低驱动要求。若第二台服务器驱动是 550.x，则 cu124 wheel 可用，cu126 wheel 不可用；若其驱动实际 ≥ 560.28.03（只是 Toolkit 为 12.4），则 cu126 wheel 也可能可用——**必须在第二台服务器实测 `nvidia-smi` 后确认**。

### 8.2 逐项分析

| 问题 | 结论 | 依据与说明 |
|---|---|---|
| 1. 当前 PyTorch 使用的 CUDA Runtime | 训练：`cu124`（`torch.version.cuda == 12.4`）；评估：`cu126`（`torch.version.cuda == 12.6`） | 第 4 节实测 |
| 2. 第二台是否可直接使用相同 PyTorch 安装包 | **训练环境：可以**（驱动 ≥ 550.54.14 且 GPU 架构受 cu124 支持）；**评估环境：不能假定可以**，cu126 需要驱动 ≥ 560.28.03 | 驱动版本待第二台核验 |
| 3. NVIDIA Driver 是否满足对应 Runtime 最低要求 | 待核验。训练需 ≥ 550.54.14；评估需 ≥ 560.28.03 | `nvidia-smi` 的 Driver Version 与 CUDA Version |
| 4. 是否存在必须重新编译的 CUDA 扩展 | **否**。两个环境均未安装 flash-attn / xformers / DeepSpeed / bitsandbytes；Triton 为 wheel 自带 `ptxas`；LLaMA-Factory 为纯 Python | `pip freeze` 与 `triton/backends/nvidia/bin/ptxas` 实测 |
| 5. FlashAttention / xformers / bitsandbytes 是否需单独安装 | **均不需要安装**（当前项目未使用） | 第 4.1 节 |
| 6. 是否需要为第二台单独准备 Conda 环境配置 | **需要**。训练环境可复用 `environment.yml` + `requirements.txt`；评估环境需单独创建 `medreason-vllm`（见附录 A），且若驱动 < 560.28.03，需为其寻找 cu124 兼容方案 | 两个环境版本冲突，不能合并 |

### 8.3 依赖复用分类结论

**可以直接复用的依赖（训练环境 `llamafactory`）**

- `torch==2.6.0+cu124`、`torchvision==0.21.0+cu124`、`torchaudio==2.6.0+cu124`
- `nvidia-cuda-runtime-cu12==12.4.127`、`nvidia-cublas-cu12==12.4.5.8`、`nvidia-cudnn-cu12==9.1.0.70`、`nvidia-nccl-cu12==2.21.5`
- `triton==3.2.0`（wheel 自带 ptxas）
- `transformers==5.8.0`、`peft==0.18.1`、`accelerate==1.11.0`、`datasets==4.0.0`、`tokenizers==0.22.2`、`safetensors==0.8.0`
- LLaMA-Factory `0.9.6.dev0`（commit `ce9dc9e072f80fa3abe0989d4ab90da25f083438`）
- 其余纯 Python / 无 CUDA 编译依赖的包（见 `requirements.txt`）

**需要单独安装的依赖**

- 评估环境 `medreason-vllm` 的全部包（与训练环境冲突，必须独立 conda 环境）：`torch==2.10.0+cu126`、`vllm==0.17.0`、`transformers==4.57.6`、`scikit-learn==1.9.1`、`opencv-python-headless==5.1.0.95` 等，完整见附录 A。
- 若第二台无法使用 cu126，则需为评估环境单独准备 cu124 兼容的 PyTorch + vLLM 组合（见 8.4）。

**需要重新编译的依赖**

- 当前项目**没有**需要重新编译的 CUDA 扩展（无 flash-attn / xformers / bitsandbytes / DeepSpeed，也无本地 C++/CUDA 扩展）。
- 若后续新增 `flash-attn`、`xformers`、`bitsandbytes` 或从源码构建 vLLM，则需针对第二台 CUDA Toolkit（12.4）与 GPU 架构重新编译；当前不需要。

**存在兼容性风险的依赖**

| 依赖 | 风险 | 说明 |
|---|---|---|
| 评估环境 `torch==2.10.0+cu126` + `vllm==0.17.0` | **高** | cu126 Runtime 要求驱动 ≥ 560.28.03；若第二台驱动仅支持 CUDA 12.4（550.x），启动会报 CUDA driver insufficient。且 PyTorch 2.10 官方 wheel 主要提供 cu126/cu128/cu130，**没有官方 cu124 wheel**，不能简单替换成 `+cu124`；vLLM 0.17.0 wheel 也按 cu126/torch 2.10 编译，换 torch 版本可能破坏 ABI |
| 系统 CUDA Toolkit 12.4 与 vLLM JIT 算子 | 中 | vLLM 部分算子/FlashInfer/CUTLASS 可能依赖系统 `nvcc`/CUDA_HOME 进行 JIT 编译；若系统仅有 12.4 Toolkit，而 torch/vLLM 为 cu126，可能出现头文件/编译器版本不一致。需在第二台实测推理是否正常 |
| 训练环境 `torch==2.6.0+cu124` | 低 | 与 CUDA 12.4 完全匹配；唯一需确认的是驱动 ≥ 550.54.14 与 GPU 架构（RTX A6000 sm_86 在支持范围内；若第二台为 Blackwell sm_120 等新架构，cu124 不支持） |
| cuDNN | 低 | 由 pip `nvidia-cudnn-cu12` 自带，不依赖系统 cuDNN |
| `cuda-toolkit==13.0.3.0` 等 cu13 包（训练环境） | 低 | 当前未被 torch 使用；安装时若 pip 解析冲突可忽略/不装，但为保持一致性已记录 |

### 8.4 评估环境在第二台的可行路径（按优先级）

1. **先核验驱动**：在第二台执行 `nvidia-smi` 查看 `Driver Version` 与 `CUDA Version`。
   - 若驱动 ≥ 560.28.03：可直接复用 `medreason-vllm` 的 cu126 安装包（系统 Toolkit 12.4 不影响 wheel 运行时，但 JIT 算子需实测）。
   - 若驱动为 550.x（仅支持 CUDA 12.4）：进入第 2/3 条。
2. **驱动升级或 CUDA Forward Compatibility**：升级 NVIDIA Driver 到 ≥ 560.28.03；或安装 `cuda-compat-12-6` 前向兼容包（需确认第二台驱动/系统支持）。属于系统级变更，需管理员评估，不在本文档自动执行范围。
3. **改用 cu124 兼容的推理栈**：选择支持 cu124 的 vLLM 版本或从源码按 CUDA 12.4 构建 vLLM，并匹配对应 PyTorch cu124 wheel（例如 torch 2.6.0+cu124 系列）。此方案需要重新验证 Qwen3.5 多模态支持与 `linear_attn` 兼容性，**标记为「待第二台服务器核验」**，不建议在未验证前直接替换。
4. **临时方案**：若第二台暂只跑训练，可先只部署 `llamafactory` 训练环境；评估仍回第一台执行，或待驱动升级后再部署评估环境。

---

## 9. 第二台服务器环境部署步骤

> 以下命令中，**需要根据第二台服务器实际情况调整**的部分已用 `# [需调整]` 标注。所有路径示例以 `/data/pz` 为 conda 根目录、项目目录 `/data/pz/CUU-Bench-Tasks` 为例；如不同请替换。

### 9.1 系统与驱动预检查（必须先做）

```bash
# 系统信息
cat /etc/os-release
uname -r
lscpu | grep -E "Model name|^CPU\(s\)|Core|Socket"
free -h
df -h /data            # [需调整] 确认数据盘空间，建议 >= 100GB 可用

# GPU 与驱动
nvidia-smi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
nvidia-smi --query-gpu=compute_cap --format=csv 2>/dev/null || true

# 系统 CUDA 工具链（仅用于了解，不决定 pip wheel 运行时）
which nvcc && nvcc --version || true
ls -l /usr/local/ | grep cuda || true

# Conda / Python
which conda && conda --version
conda env list
```

**判定标准**：

- 训练环境：Driver ≥ **550.54.14**，且 GPU 架构为 cu124 支持范围（RTX A6000 sm_86 支持；若为 Blackwell 等新架构需另行核验）。
- 评估环境：Driver ≥ **560.28.03** 才可直接用 cu126 wheel；否则按 8.4 节处理，并在部署前记录决策。

### 9.2 获取项目代码

```bash
# [需调整] 目标目录；私有仓库需要先配置 Git 凭据（SSH Key 或 credential helper）
# 不要把 Token / 密码写入脚本或仓库
cd /data/pz
git clone https://github.com/ZhePeng-code/CUU-Bench.git CUU-Bench-Tasks
cd CUU-Bench-Tasks
git checkout master
git log --oneline -1
```

> 若第二台无法访问 GitHub，可通过 Xftp 从第一台复制项目目录（至少包含代码、`configs/`、`tasks/*/metadata/`、`docs/`），再在第二台执行 `git init`/添加 remote 或直接使用。后续同步建议用 `git pull origin master`。

### 9.3 部署训练环境 `llamafactory`

```bash
# [需调整] conda 根目录/环境名；以下假设 conda 在 /data/pz/enter
conda create -n llamafactory python=3.11.17 pip=26.2.1 -y
conda activate llamafactory

# 1) 先装 CUDA 12.4 专用 PyTorch（来源：PyTorch 官方 cu124 索引）
pip install --index-url https://download.pytorch.org/whl/cu124 \
  torch==2.6.0+cu124 torchvision==0.21.0+cu124 torchaudio==2.6.0+cu124

# 2) 安装其余锁定依赖（requirements.txt 内含 --extra-index-url cu124 与 llamafactory git 提交）
cd /data/pz/CUU-Bench-Tasks
pip install -r requirements.txt

# 3) 如需与第一台一致的 LLaMA-Factory 本地 editable 安装（推荐，便于对齐源码）：
#    先克隆固定 commit，再 editable 安装；若已由 requirements.txt 安装非 editable 版本，可先卸载再装
git clone https://github.com/hiyouga/LLaMA-Factory.git /data/pz/LLaMA-Factory   # [需调整] 目录
cd /data/pz/LLaMA-Factory
git checkout ce9dc9e072f80fa3abe0989d4ab90da25f083438
pip install -e .

# 4) 验证
cd /data/pz/CUU-Bench-Tasks
/data/pz/enter/envs/llamafactory/bin/python -c "import torch, transformers, peft, llamafactory; print(torch.__version__, torch.version.cuda, transformers.__version__, peft.__version__, llamafactory.__version__)"
```

> 离线场景：第二台若不能访问 PyPI / GitHub，可在第一台用 `pip download` 准备 wheel，或通过 Xftp 复制 `/data/pz/LLaMA-Factory` 源码及已下载 wheel；`requirements.txt` 中 `llamafactory @ git+...` 一行可改为在本地源码目录执行 `pip install -e .`。**不要直接把第一台的整个 conda 环境目录拷贝到不同 CUDA/驱动环境**，优先按包重装。

### 9.4 部署评估环境 `medreason-vllm`

> 仅在第二台驱动满足 cu126 要求（或已决定采用 8.4 节的兼容方案）时执行。若驱动仅 550.x，先暂停此步并与管理员确认方案。

```bash
conda create -n medreason-vllm python=3.11.18 pip=26.2.2 -y
conda activate medreason-vllm

# 1) CUDA 12.6 专用 PyTorch（来源：PyTorch 官方 cu126 索引）
pip install --index-url https://download.pytorch.org/whl/cu126 \
  torch==2.10.0+cu126 torchvision==0.25.0+cu126 torchaudio==2.10.0+cu126

# 2) 将本文档“附录 A”的完整 pip 列表保存为 /tmp/eval-requirements.txt 后安装
#    （注意：先装 torch，避免 vLLM 解析依赖时替换 torch 版本）
pip install -r /tmp/eval-requirements.txt

# 3) 验证
/data/pz/enter/envs/medreason-vllm/bin/python -c "import torch, vllm, transformers, sklearn; print(torch.__version__, torch.version.cuda, vllm.__version__, transformers.__version__, sklearn.__version__)"
```

### 9.5 通过 Xftp 迁移大文件

在第二台创建对应目录后，使用 Xftp 从第一台复制（**不通过 Git**，这些路径被 `.gitignore` 忽略）：

| 第一台路径 | 大小（参考） | 是否必须 | 说明 |
|---|---|---|---|
| `/data/lvlm-checkpoints(shared)/qwen3-5-2B/` | 约 4.5 GB | 必须 | 基座模型；可迁移到第二台相同路径或自定义路径 |
| `CUU-Bench-Tasks/tasks/T1_VIEW_CLASSIFICATION/` | 约 108 MB（含 gitignored 的 `data/*.jsonl`） | 必须 | 训练/验证/测试集索引与 metadata；Git 仓库仅含 README/metadata，`data/*.jsonl` 需 Xftp 补齐 |
| `CUU-Bench-Tasks/derived_media/T1_VIEW_CLASSIFICATION/` | 约 5.6 GB | 必须 | 单图 PNG 媒体，样本通过相对路径引用 |
| `CUU-Bench-Tasks/train/experiments/data/` | 较小 | 可选 | 可由 `train/src/data_converter.py` 重新生成；也可直接复制 |
| `CUU-Bench-Tasks/train/experiments/lora_sft_vision/` 等 checkpoint | 约 44 GB（全目录） | 按需 | 若要续训或直接评估已有模型则复制对应目录；不要全量复制不需要的 checkpoint |
| `CUU-Bench-Tasks/evaluate/results/` | 视实验而定 | 可选 | 历史评估结果；如需保留对比可复制 |

> 第一台 `/data` 剩余空间仅约 118 GB，迁移前建议先清理不再需要的临时文件；第二台需预留至少 60–100 GB（模型 + 媒体 + 训练/评估产物）。

### 9.6 路径适配（第二台与第一台路径不同时）

```bash
# 1) 环境变量覆盖（脚本均支持 PYTHON_BIN / MODEL_PATH）
export PYTHON_BIN=/data/pz/enter/envs/llamafactory/bin/python          # [需调整] 训练
export PYTHON_BIN=/data/pz/enter/envs/medreason-vllm/bin/python       # [需调整] 评估
export MODEL_PATH="/data/lvlm-checkpoints(shared)/qwen3-5-2B"          # [需调整] 模型路径（注意引号）

# 2) 若项目不在 /data/pz/CUU-Bench-Tasks，修改 configs/data_roots.yaml 的 linux 段：
#    TASK_PROJECT_ROOT / T1_MEDIA_ROOT / PUBLIC_DATA_ROOT 等

# 3) 训练/合并时覆盖模型路径（无需改代码）
bash train/scripts/train_lora.sh --set model_name_or_path="/your/model/path"
bash train/scripts/merge_lora.sh --adapter-path <adapter> --export-dir <out> --base-model "/your/model/path"

# 4) 评估时覆盖模型路径
bash evaluate/scripts/run_evaluation.sh --config evaluate/config/baseline.yaml \
  --model-path "/your/model/path" --experiment-group baseline --experiment-name qwen3_5_2b_zeroshot
```

> 也可在第二台创建同名软链接（如 `/data/pz/enter/envs`、`/data/lvlm-checkpoints(shared)`）以完全复用脚本默认值；但需确保软链接目标真实存在。

---

## 10. 环境验证命令

### 10.1 系统/GPU/CUDA 检查

```bash
nvidia-smi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
nvcc --version || true
ls -l /usr/local/cuda* 2>/dev/null || true
```

### 10.2 训练环境检查

```bash
PY=/data/pz/enter/envs/llamafactory/bin/python    # [需调整] 实际路径
$PY - <<'PY'
import sys, torch, transformers, peft, accelerate, datasets, llamafactory
print("python:", sys.version.split()[0])
print("torch:", torch.__version__, "cuda:", torch.version.cuda, "cudnn:", torch.backends.cudnn.version())
print("cuda_available:", torch.cuda.is_available(), "device_count:", torch.cuda.device_count())
print("transformers:", transformers.__version__, "peft:", peft.__version__)
print("accelerate:", accelerate.__version__, "datasets:", datasets.__version__)
print("llamafactory:", llamafactory.__version__, llamafactory.__file__)
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"gpu[{i}]: {p.name} {p.total_memory/1024**3:.1f}GB cc={p.major}.{p.minor}")
x = torch.randn(8, 8, device="cuda")
print("matmul ok:", float((x @ x).sum()))
PY
llamafactory-cli version || true
```

### 10.3 评估环境检查

```bash
PY=/data/pz/enter/envs/medreason-vllm/bin/python   # [需调整] 实际路径
$PY - <<'PY'
import sys, torch, vllm, transformers, sklearn, numpy
print("python:", sys.version.split()[0])
print("torch:", torch.__version__, "cuda:", torch.version.cuda, "cudnn:", torch.backends.cudnn.version())
print("cuda_available:", torch.cuda.is_available(), "device_count:", torch.cuda.device_count())
print("vllm:", vllm.__version__, "transformers:", transformers.__version__)
print("sklearn:", sklearn.__version__, "numpy:", numpy.__version__)
PY
```

### 10.4 项目级校验

```bash
cd /data/pz/CUU-Bench-Tasks
export PYTHON_BIN=/data/pz/enter/envs/llamafactory/bin/python   # [需调整]
export MODEL_PATH="/data/lvlm-checkpoints(shared)/qwen3-5-2B"    # [需调整]

# 训练环境 + 模型文件 + 数据集 + 数据转换 + 两份配置 dry-run（不加载模型、不训练）
bash train/scripts/validate_environment.sh

# 配置解析 dry-run（可选单独执行）
$PYTHON_BIN train/src/train_launcher.py --config train/config/sft_lora.yaml --dry-run
$PYTHON_BIN train/src/train_launcher.py --config train/config/sft_full.yaml --dry-run

# 评估结果复算校验（不占用 GPU，基于已有 predictions.jsonl）
bash evaluate/scripts/run_evaluation.sh --recompute-from evaluate/results/baseline/20261227_150305_qwen3_5_2b_zeroshot

# GPU 冒烟评估（可选，会占用 GPU 并生成独立新结果目录；非正式结果）
# 先确认 CUDA_VISIBLE_DEVICES 指定的卡空闲
CUDA_VISIBLE_DEVICES=0 bash evaluate/scripts/run_baseline.sh --limit 4 \
  --experiment-group smoke --experiment-name smoke_verify
```

> 正式训练前请再次确认 `sft_full.yaml` 的 `resume_from_checkpoint` 已设为 `null`（无 checkpoint 时 `true` 会直接报错）。

---

## 11. 常见问题及解决方案

| 问题 | 现象 | 原因 | 解决方案 |
|---|---|---|---|
| 评估环境启动报 CUDA driver 版本不足 | `RuntimeError: CUDA driver version is insufficient for CUDA runtime version` 或 `torch.cuda.is_available() == False` | `torch 2.10.0+cu126` 需要驱动 ≥ 560.28.03，而第二台驱动仅支持 CUDA 12.4 | 核验 `nvidia-smi`；升级驱动 / 使用 CUDA 前向兼容 / 采用 cu124 兼容推理栈（见 8.4） |
| conda 命令打印 entry point 告警 | `Error while loading conda entry point: conda-anaconda-tos ...` | conda 插件与 conda 26.9.1 版本不兼容 | 告警不影响 `conda create/list/env list`，可忽略；若需消除可移除对应插件（非本项目必需，未执行） |
| 直接把 LoRA Adapter 传给 vLLM 评估失败 | `IndexError`（`linear_attn` 模块） | vLLM 0.17 对 Qwen3.5 LoRA 适配不完整 | 先用 `bash train/scripts/merge_lora.sh` 合并 Adapter，再评估合并后的完整模型 |
| Full SFT 首次训练报无 checkpoint | `No valid checkpoint found` | `sft_full.yaml` 中 `resume_from_checkpoint: true` 但输出目录无 checkpoint | 首次训练改为 `null`（或 `--set resume_from_checkpoint=null`），有 checkpoint 后再设为 `true` 或指定路径 |
| 训练 OOM | CUDA out of memory（尤其视觉塔+LoRA 或 Full SFT） | 冻结语言模型时视觉塔+projector+LoRA 显存占用高 | 降低 `per_device_train_batch_size`、提高 `gradient_accumulation_steps` 保持等效 batch；确保 `gradient_checkpointing: true`、`bf16: true` |
| 模型路径带括号导致命令失败 | shell 解析错误 / 找不到路径 | 路径为 `/data/lvlm-checkpoints(shared)/qwen3-5-2B` | 所有 shell 中加引号；YAML 中已加引号 |
| 训练与评估依赖混装 | transformers 版本冲突、`ImportError` | 两环境分别要求 transformers 5.8.0 与 4.57.6、torch 2.6 与 2.10 | 严格使用两个独立 conda 环境，不要 `pip install` 混装 |
| `transformers` 不识别 Qwen3.5 | `KeyError`/`ValueError: model type qwen3_5` | 版本过旧 | 训练用 transformers 5.8.0；评估用 vLLM 0.17.0 + transformers 4.57.6 |
| `test/test_qwen_vl.py` 报缺 `qwen_vl_utils` | `ModuleNotFoundError: qwen_vl_utils` | 该辅助脚本依赖未安装 | 不影响主流程；如确需运行可单独安装 `qwen-vl-utils`（本次未安装） |
| 数据/图片找不到 | 评估或训练报文件不存在 | `tasks/*/data/*.jsonl`、`derived_media/` 被 `.gitignore` 忽略，未随 Git 同步 | 通过 Xftp 补齐；并检查 `configs/data_roots.yaml` 的 `T1_MEDIA_ROOT` |
| 第二台 `pip install -r requirements.txt` 找不到 `torch==2.6.0+cu124` | `No matching distribution found` | 未启用 PyTorch cu124 索引 | `requirements.txt` 已含 `--extra-index-url https://download.pytorch.org/whl/cu124`；也可先单独执行带 `--index-url` 的 torch 安装命令 |
| vLLM 推理时 JIT 编译算子失败 | nvcc/header 相关错误 | 系统 CUDA Toolkit 12.4 与 cu126 torch/vLLM 混用 | 安装 CUDA 12.6 Toolkit 或确认 vLLM 使用预编译算子；记录为待第二台核验项 |
| 磁盘空间不足 | 复制/保存 checkpoint 失败 | 第一台 `/data` 使用率 100%，仅剩约 118G | 迁移前清理临时文件；第二台预留 ≥ 60–100G，按需只复制必要 checkpoint |

---

## 12. 尚未确认的事项（待第二台服务器核验）

以下信息在第一台服务器无法确定，**部署前必须在第二台实测并记录**：

1. 第二台服务器的 NVIDIA Driver 精确版本与 `nvidia-smi` 显示的 CUDA Version（决定训练 cu124 / 评估 cu126 是否可用）。
2. 第二台 GPU 型号、数量、显存与计算能力（`compute_cap`）；若为 Blackwell 等新架构，cu124 是否支持需核验。
3. 第二台系统 CUDA Toolkit 精确版本、`nvcc` 版本、系统 cuDNN 版本（若有）。
4. 第二台 CPU/内存/磁盘容量及 `/data` 等数据盘可用空间。
5. 第二台是否能访问 GitHub（私有仓库凭据配置方式）、PyPI、`download.pytorch.org`；若离线，需准备离线 wheel 与 LLaMA-Factory 源码。
6. vLLM 0.17.0 是否有 cu124 兼容的官方 wheel / 源码构建方案；若第二台驱动 < 560.28.03，需要确定采用驱动升级、CUDA 前向兼容还是替换推理栈。
7. 第二台是否允许/能够升级 NVIDIA Driver（涉及系统级变更）。
8. 第二台项目目录是否使用 `/data/pz/CUU-Bench-Tasks`，以及模型是否放置于 `/data/lvlm-checkpoints(shared)/qwen3-5-2B`；若不同，需同步调整 `configs/data_roots.yaml` 与启动参数。
9. 第二台 Conda 版本与根目录（第一台为 `/data/pz/enter`，conda 26.9.1，base Python 3.14.7）。
10. 第二台 GPU 是否被其他用户/任务占用，以及 `CUDA_VISIBLE_DEVICES` 的分配方式。
11. 第一台系统级 cuDNN 在 12.x 目录未发现（仅 11.8 有 8.7.0），若第二台需要系统级 cuDNN 用于 JIT/编译，需单独确认。
12. 第一台 `/data` 磁盘已接近满载（剩余约 118G），大规模 checkpoint/媒体迁移需另行规划存储。

---

## 附录 A：评估环境 `medreason-vllm` 完整 pip 依赖

> 用途：在第二台创建独立评估环境时使用。先安装 `torch==2.10.0+cu126` / `torchvision==0.25.0+cu126` / `torchaudio==2.10.0+cu126`（来源 `https://download.pytorch.org/whl/cu126`），再安装下列包。若第二台驱动 < 560.28.03，请勿直接执行，按第 8.4 节处理。

```text
accelerate==1.16.0
agent-detector==2.0.0
aiohappyeyeballs==2.7.1
aiohttp==3.14.5
aiosignal==1.4.0
annotated-doc==0.0.7
annotated-types==0.8.0
anthropic==2.14.0
anyio==4.16.0
apache-tvm-ffi==0.1.11
astor==0.8.1
attrs==26.1.0
blake3==1.0.11
cachetools==8.0.3
cbor2==6.3.0
certifi==2026.11.20
cffi==2.1.1
charset-normalizer==3.5.3
click==8.5.1
cloudpickle==3.1.3
compressed-tensors==0.13.0
contourpy==1.3.3
cryptography==50.0.2
cuda-bindings==12.9.4
cuda-core==1.3.1
cuda-pathfinder==1.9.1
cuda-python==12.9.4
cuda-tile==1.8.1
cuda-toolkit==12.9.1
cupy-cuda12x==14.2.0
cycler==0.12.1
depyf==0.20.0
detect-installer==0.2.1
dill==0.4.1
diskcache==5.6.3
distro==1.9.0
dnspython==2.9.2
docstring_parser==0.18.0
einops==0.8.2
email-validator==2.4.0
fastapi==0.136.3
fastapi-cli==0.0.34
fastapi-cloud-cli==0.28.1
fastar==0.12.0
fastsafetensors==0.5.0
filelock==4.3.1
flashinfer-python==0.6.4
fonttools==4.69.1
frozenlist==1.8.0
fsspec==2026.9.0
gguf==0.19.0
googleapis-common-protos==1.76.0
grpcio==1.85.4
grpcio-reflection==1.85.4
h11==0.16.0
hf-xet==1.8.0
httpcore==1.0.9
httpcore2==2.16.2
httptools==0.9.0
httpx==0.29.0
httpx2==2.16.2
huggingface_hub==0.36.2
humming-kernels==0.1.17
idna==3.20
ijson==3.6.0
instanttensor==0.2.3
interegular==0.3.3
Jinja2==3.1.6
jiter==0.19.0
jmespath==1.1.0
joblib==1.6.0
jsonschema==4.26.0
jsonschema-specifications==2025.9.1
kaldi_native_fbank==1.23.3
kiwisolver==1.5.1
lark==1.2.2
llguidance==1.3.0
llvmlite==0.44.0
lm-format-enforcer==0.11.3
loguru==0.8.0
markdown-it-py==4.3.0
MarkupSafe==3.0.4
matplotlib==3.11.2
mcp==2.3.0
mcp-types==2.3.0
mdurl==0.1.2
mistral_common==1.13.1
ml_dtypes==0.7.0
model-hosting-container-standards==0.1.16
mpmath==1.3.0
msgpack==1.2.4
msgspec==0.22.0
multidict==7.2.1
narwhals==2.31.0
nccl-extensions==0.2.0
nccl4py==0.6.0
networkx==3.6.1
ninja==1.13.2
numba==0.61.2
numpy==2.2.6
nvidia-cublas-cu12==12.6.4.1
nvidia-cuda-cccl==13.3.5.0.6
nvidia-cuda-crt==13.5.37
nvidia-cuda-cupti-cu12==12.6.80
nvidia-cuda-nvcc==13.5.37
nvidia-cuda-nvrtc==13.5.37
nvidia-cuda-nvrtc-cu12==12.6.77
nvidia-cuda-runtime==13.5.37
nvidia-cuda-runtime-cu12==12.6.77
nvidia-cudnn-cu12==9.10.2.21
nvidia-cudnn-frontend==1.33.0
nvidia-cufft-cu12==11.3.0.4
nvidia-cufile-cu12==1.11.1.6
nvidia-curand-cu12==10.3.7.77
nvidia-cusolver-cu12==11.7.1.2
nvidia-cusparse-cu12==12.5.4.2
nvidia-cusparselt-cu12==0.7.1
nvidia-cutlass-dsl==4.8.0
nvidia-cutlass-dsl-libs-base==4.8.0
nvidia-cutlass-dsl-libs-core==4.8.0
nvidia-cutlass-dsl-libs-cu12==4.8.0
nvidia-cutlass-dsl-libs-cu13==4.8.0
nvidia-ml-py==13.615.71
nvidia-nccl-cu12==2.27.5
nvidia-nvjitlink-cu12==12.6.85
nvidia-nvshmem-cu12==3.4.5
nvidia-nvtx-cu12==12.6.77
nvidia-nvvm==13.5.37
nvtx==0.2.15
openai==2.24.0
openai-harmony==0.0.8
opencv-python-headless==5.1.0.95
opentelemetry-api==1.45.2
opentelemetry-exporter-http-transport==0.66b2
opentelemetry-exporter-otlp==1.45.2
opentelemetry-exporter-otlp-common==0.66b2
opentelemetry-exporter-otlp-proto-common==1.45.2
opentelemetry-exporter-otlp-proto-grpc==1.45.2
opentelemetry-exporter-otlp-proto-http==1.45.2
opentelemetry-proto==1.45.2
opentelemetry-sdk==1.45.2
opentelemetry-semantic-conventions==0.66b2
opentelemetry-semantic-conventions-ai==0.5.1
oss-harmony==0.0.12
outlines_core==0.2.11
packaging==26.4
pandas==3.1.2
partial-json-parser==0.2.1.1.post7
pillow==13.0.0
prometheus-fastapi-instrumentator==8.1.0
prometheus_client==0.26.0
propcache==0.5.4
protobuf==7.36.2
psutil==7.2.2
py-cpuinfo==9.0.0
pyarrow==26.0.1
pybase64==1.5.2
pycountry==26.2.16
pycparser==3.12
pydantic==2.14.4
pydantic-extra-types==2.11.1
pydantic-settings==2.16.3
pydantic_core==2.50.5
Pygments==2.21.0
PyJWT==2.15.1
pynvvideocodec==2.0.4
pyparsing==3.3.4
python-dateutil==4.0.0
python-dotenv==1.2.4
python-json-logger==4.2.0
python-multipart==0.0.34
PyYAML==6.0.4
pyzmq==27.3.0
quack-kernels==0.6.5
ray==2.60.1
referencing==0.37.0
regex==2026.11.25
requests==2.34.2
rich==15.0.0
rich-toolkit==0.20.6
rignore==0.8.1
rpds-py==2026.9.1
safetensors==0.8.0
scikit-learn==1.9.1
scipy==1.17.1
sentencepiece==0.2.3
sentry-sdk==3.0.1
setproctitle==1.3.8
shellingham==1.5.4
sniffio==1.3.1
sse-starlette==3.7.1
starlette==1.10.0
supervisor==4.3.0
sympy==1.14.0
tabulate==0.10.0
threadpoolctl==3.8.0
tiktoken==0.14.0
tilelang==0.1.12
tokenizers==0.22.2
tokenspeed-mla==0.2.15
tokenspeed-triton==3.9.10.post20261028
torch==2.10.0+cu126
torch_c_dlpack_ext==0.1.5
torchaudio==2.10.0+cu126
torchcodec==0.16.0+cu129
torchvision==0.25.0+cu126
tqdm==4.70.1
transformers==4.57.6
triton==3.6.0
truststore==0.10.5
typer==0.29.3
typing-inspection==0.4.5
typing_extensions==4.16.0
tzdata==2026.6
urllib3==2.8.0
uvicorn==0.54.0
uvloop==0.23.0
vllm==0.17.0
watchfiles==1.3.0
websockets==17.4
xgrammar==0.1.29
yarl==1.25.1
z3-solver==4.15.4.0
```

## 附录 B：关键路径与版本速查

| 项目 | 第一台服务器路径/版本 |
|---|---|
| 项目根目录 | `/data/pz/CUU-Bench-Tasks` |
| Git remote / 分支 / 基线 commit | `https://github.com/ZhePeng-code/CUU-Bench.git` / `master` / `ed90120`（Initial project version） |
| 训练环境 | `/data/pz/enter/envs/llamafactory`（Python 3.11.17，torch 2.6.0+cu124，transformers 5.8.0，LLaMA-Factory 0.9.6.dev0） |
| 评估环境 | `/data/pz/enter/envs/medreason-vllm`（Python 3.11.18，torch 2.10.0+cu126，vllm 0.17.0，transformers 4.57.6） |
| LLaMA-Factory 源码 | `/data/pz/LLaMA-Factory`，commit `ce9dc9e072f80fa3abe0989d4ab90da25f083438` |
| 基座模型 | `/data/lvlm-checkpoints(shared)/qwen3-5-2B`（Qwen3_5ForConditionalGeneration，bf16） |
| 数据集 | `tasks/T1_VIEW_CLASSIFICATION`（含 `data/*.jsonl`，需 Xftp） |
| 媒体文件 | `derived_media/T1_VIEW_CLASSIFICATION`（约 5.6 GB，需 Xftp） |
| 训练输出 | `train/experiments/`（约 44 GB，gitignored） |
| 评估结果 | `evaluate/results/`（gitignored） |
