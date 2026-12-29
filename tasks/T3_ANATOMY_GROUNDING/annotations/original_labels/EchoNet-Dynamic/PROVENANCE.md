# EchoNet-Dynamic 原始标签副本

- `FileList.csv`、`VolumeTracings.csv` 为 `EchoNet-Dynamic.zip::EchoNet-Dynamic/` 内原文件的字节级副本（未修改）。
- `VolumeTracings.csv`：每行是描记上的一对坐标端点（X1,Y1,X2,Y2）及 Frame；官方数据页说明：
  第一对坐标为 LV 长轴的方向与长度，后续成对坐标为从心尖到二尖瓣装置的短轴径线；两个 Frame 对应 end-systole 与 end-diastole 描记。
- **不是**密集多边形轮廓点集；本任务按全部端点取包围盒（见 metadata/bbox_derivation_rules.md）。
- 许可：Stanford EchoNet-Dynamic Research Use Agreement（非商业研究用，不再分发）。
