# T3 质量审计 · ANATOMY_GROUNDING (Stage 1)

## 总览
- 样本 **26023**：CAMUS 6000（{'train': 4800, 'test': 600, 'val': 600}）；EchoNet-Dynamic 20023（{'val': 2571, 'train': 14902, 'test': 2550}）。
- 合并 by split：{'train': 19702, 'test': 3150, 'val': 3171}；重复 sample_id **0**；bbox 全部在 [0,1] 内且 x0<x1 / y0<y1。

## CAMUS
- 患者目录 500；官方 split 患者数 {'train': 400, 'val': 50, 'test': 50}；缺失 split 0；split 无目录 0。
- 图像处理 2000；缺失图像 0；mask 非整数 0；意外标签 0；类缺失 0。
- 每类样本：{'LV_cavity': 2000, 'Myocardium': 2000, 'LA': 2000}；bbox 宽 {'min': 0.0683, 'max': 0.7074, 'median': 0.2698}，高 {'min': 0.0084, 'max': 0.9144, 'median': 0.4658}。

## EchoNet-Dynamic
- FileList 10030；zip avi 10030；描记行 425010；描记视频 10025；描记帧 20048。
- 排除：视频不在 FileList **1**（帧 2）；端点越界帧 **25**（视频 22）；视频缺失 zip 0；帧号越界 0。
- 有效样本 **20023**；bbox 宽 {'min': 0.0794, 'max': 0.883, 'median': 0.2684}，高 {'min': 0.2413, 'max': 0.9557, 'median': 0.4659}。

## 说明/限制
- 两个来源派生规则不同（CAMUS mask 像素含 `+1` 边界；EchoNet-Dynamic 端点连续坐标不含 `+1`），统一写在 `metadata/bbox_derivation_rules.md`。
- EchoNet-Dynamic 的 Frame 不在此阶段标 ED/ES；该语义留 T4 核验。
- 未纳入：EchoNet-LVH（无轮廓，仅卡尺线→T6）、SegRWMA、U2-Bench。
