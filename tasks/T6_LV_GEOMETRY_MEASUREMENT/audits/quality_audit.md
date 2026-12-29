# T6 质量审计 · LV_GEOMETRY_MEASUREMENT (Stage 1)

- 来源：EchoNet-LVH `MeasurementsList.csv`（zip 内只读）。
- 行：46699 原始 → **46650 有效** / 49 非法；涉及视频 12000 → 有效 11987 / 排除 **13**。
- 非法字段分布：`{'Frames': 12, 'FPS': 37}`（其中 `Frames` 非数值 12 行疑似 PHI，已脱敏不复发；`FPS` 为空 37 行）。
- 样本：**23189**（按视频 × 相位 × 帧聚合，每组 1–3 个测量）；split {'train': 20233, 'val': 2273, 'test': 683}；phase {'ED': 11882, 'ES': 11307}；组大小分布 {1: 11403, 2: 111, 3: 11675}。
- 每类测量出现次数（组内项）：{'IVSd': 11743, 'LVIDd': 11794, 'LVPWd': 11733, 'LVIDs': 11302, 'IVSs': 32, 'LVPWs': 46}。
- 校验：有效视频在 zip 中 11987/11987；视频跨 split 0；同 (视频,Calc,帧) 重复 0；同帧同时含 ED/ES 0；归一化端点范围 x[0.138,0.734] y[0.208,0.910]。
- 待核：CalcValue 单位（本构建按 cm→mm ×10，provisional）；相位由 Calc 后缀 d/s 映射；无患者键无法独立复核患者级 split。
- PII 处理：原始 CSV 未复制进任务目录；仅生成脱敏副本（非数值 Frames → `[REDACTED_SUSPECTED_PHI]`）。建议向数据发布方报告。
