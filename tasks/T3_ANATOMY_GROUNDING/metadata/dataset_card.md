# T3 · ANATOMY_GROUNDING —— 数据卡（Stage 1 已构建部分）

- 任务：心脏结构感知与定位（规范 §3 T3）；输出结构类别 + 归一化 bbox（E4 由专家 mask/描记派生）。
- 已构建来源：
  1. **CAMUS**（`K01_CAMUS`）：2,000 张 ED/ES 单帧 × 3 类（LV_cavity / Myocardium / LA）→ **6000** 样本；官方患者级 split（400/50/50）。
  2. **EchoNet-Dynamic**（`K02_ECHONET_DYNAMIC`）：20,048 个在 FileList 的描记帧 → 排除 25 个越界帧 → **20023** 个 LV_cavity 样本；官方 train/val/test。
- 样本：`indexes/anatomy_grounding.jsonl`，合计 **26023** 行。
  - 字段：`sample_id`、`task_id`、`source_dataset`、`input`、`question`、`target`、`split`（§6.1 最小字段）。
  - CAMUS input：`{"media_ref":"K01_CAMUS:database_nifti/<patient>/<patient>_<view>_<phase>.nii.gz"}`
  - EchoNet-Dynamic input：`{"media_ref":"K02_ECHONET_DYNAMIC:EchoNet-Dynamic.zip::EchoNet-Dynamic/Videos/<FileName>.avi","frame_index":<Frame>}`
  - target：`{"objects":[{"class":"<class>","bbox":[x_min,y_min,x_max,y_max]}]}`
- 派生规则：`metadata/bbox_derivation_rules.md`；映射：`annotations/normalized_labels/structure_label_mapping.csv`。
- 原始标签：`annotations/original_labels/CAMUS/camus_gt_manifest.csv`（引用 mask，不复制）；`annotations/original_labels/EchoNet-Dynamic/{FileList.csv,VolumeTracings.csv}` 原样副本。
- 划分：`splits/CAMUS_patient_split.csv`（患者级）、`splits/EchoNet-Dynamic_video_split.csv`。
- 审计：`audits/quality_audit.md` / `.json`。
- 未纳入：EchoNet-LVH（卡尺线非轮廓 → T6）、SegRWMA（语义待核）、U2-Bench（candidate/许可）。
