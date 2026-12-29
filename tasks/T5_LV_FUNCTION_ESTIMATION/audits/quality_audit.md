# T5 质量审计 · LV_FUNCTION_ESTIMATION (Stage 1)

- 来源：EchoNet-Dynamic `FileList.csv`（`K02_ECHONET_DYNAMIC`，只读 zip 内 CSV）。
- 样本：**10030**；split：{'val': 1288, 'train': 7465, 'test': 1277}。
- 核验：FileList 10030 行、zip 内 `.avi` 10030 个；缺失视频 0；重复 FileName 0；split 非法 0；数值非法 0。
- 数值范围：
  - EF_percent：{'min': 6.907258122, 'p05': 27.87701405, 'median': 59.20887656, 'p95': 69.07367433, 'max': 96.96723658}
  - EDV_ml：{'min': 12.61867129, 'p05': 40.34194886, 'median': 82.08116352, 'p95': 173.1309869, 'max': 695.0360254}
  - ESV_ml：{'min': 4.350710186, 'p05': 14.21661484, 'median': 33.58869199, 'p95': 108.166495, 'max': 612.4898146}
- 关系自检：`EF = (EDV-ESV)/EDV*100` 最大绝对误差 **6.56e-08**（与原始 EF 一致）。
- 限制与待核：
  1. `FileList.csv` 无患者键，官方 split 是否患者级无法本地复核（按官方 split 使用）。
  2. EF 单位（%）由官方数据集页明确；EDV/ESV 的 mL 单位名依据规范 §5.2 schema，原始 CSV 未标单位（待提供方确认）。
  3. 未纳入 CAMUS EF（定义来源待核）与私有 EF（目测弱标签、分离）。
