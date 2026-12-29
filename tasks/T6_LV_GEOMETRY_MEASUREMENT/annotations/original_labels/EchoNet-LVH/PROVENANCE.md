# 原始标签来源与脱敏说明（EchoNet-LVH MeasurementsList.csv）

- 原始来源：`K03_ECHONET_LVH:EchoNet-LVH.zip::MeasurementsList.csv`（46,699 行 + 表头）
- **未复制未脱敏原表**：原始表中 12 行的 `Frames` 字段为非数值字符串（形态疑似个人姓名/PHI，涉 12 行）。
- 本目录 `MeasurementsList_sanitized.csv`：逐行保留所有字段原值，仅将上述非数值 `Frames` 单元替换为 `[REDACTED_SUSPECTED_PHI]`；另 37 行 `FPS` 为空字符串，保持原样。
- 样本索引已**整段排除**含非法数值字段的行（49 行 / 13 视频；所有非法行所属视频均无有效行）。
- 建议：向数据发布方报告该字段异常并确认 PHI 风险；不要在公开报告/日志中复现原值。
