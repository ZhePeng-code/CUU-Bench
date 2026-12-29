# T5 · LV_FUNCTION_ESTIMATION —— 数据卡（Stage 1）

- 任务：左室整体收缩功能定量估计（规范 §3 T5）。
- 数据源：EchoNet-Dynamic（`K02_ECHONET_DYNAMIC`，Stanford Research Use Agreement）。
- 媒体：`EchoNet-Dynamic.zip::EchoNet-Dynamic/Videos/<FileName>.avi`（A4C 合集，112×112 等原始发布尺寸；不复制视频）。
- 标签：`FileList.csv` 的 EF、EDV、ESV —— 注册超声技师测量 + 三级超声医师审核（E2 临床工作流测量，不是逐帧人工视觉真值）。
- 样本：`indexes/lv_function_estimation.jsonl`，10030 行。
  - `input`: `{"media_ref": "K02_ECHONET_DYNAMIC:EchoNet-Dynamic.zip::EchoNet-Dynamic/Videos/<FileName>.avi"}`
  - `target`: `{"EF_percent": <float>, "EDV_ml": <float>, "ESV_ml": <float>}`
  - `question`: 请根据该段心尖四腔心视频，估计左室射血分数（EF）、舒张末期容积（EDV）和收缩末期容积（ESV）。
  - `split`: train / val / test（官方 FileList.Split 归一化）。
- 原始标签副本：`annotations/original_labels/EchoNet-Dynamic/FileList.csv`。
- 划分：`splits/EchoNet-Dynamic_official_split.csv`。
- 审计：`audits/quality_audit.md` / `.json`。
- 未纳入：CAMUS EF（定义/来源待核）、私有 EF（目测弱标签，必须分开）；未构建 T5 的 CAMUS 补充子集。
