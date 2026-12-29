# CAMUS 原始标签说明

- 原始标签为 `database_nifti/<patient>/<patient>_<view>_<phase>_gt.nii.gz` 专家手工分割 mask（float32，像素值 0–3）。
- `camus_gt_manifest.csv` 逐文件登记 2,000 个 ED/ES 图像的 mask 路径、尺寸、出现的标签值与官方 split；**未复制 mask 文件**（随原始数据只读引用）。
- 标签定义来自 CAMUS_public/README.md §5：0=背景，1=左心室腔（LV cavity），2=心肌（Myocardium），3=左心房（Left Atrium）。
- 原始 split：`database_split/subgroup_training/validation/testing.txt`（400/50/50 患者）。
