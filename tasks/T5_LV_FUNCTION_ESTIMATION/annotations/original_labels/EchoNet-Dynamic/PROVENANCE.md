# 原始标签来源（EchoNet-Dynamic FileList.csv）

- 来源归档：`K02_ECHONET_DYNAMIC:EchoNet-Dynamic.zip::EchoNet-Dynamic/FileList.csv`
- 本目录文件：`FileList.csv`（zip 成员字节级副本，未修改）
- 列：`FileName,EF,ESV,EDV,FrameHeight,FrameWidth,FPS,NumberOfFrames,Split`
- 单位说明：EF 为百分比（官方 EchoNet-Dynamic 数据集页原文 "ejection fraction is expressed as a percentage"）；
  EDV/ESV 采用规范 §5.2 schema 的 `EDV_ml`/`ESV_ml` 字段名（原始 CSV 未标注单位，量级与 mL 相符，待数据提供方确认）。
- 标签性质：注册超声技师测量、三级超声医师审核（E2 临床工作流测量），非逐帧人工视觉真值。
- 许可：Stanford EchoNet-Dynamic Research Use Agreement（非商业研究用，不得再分发）。
