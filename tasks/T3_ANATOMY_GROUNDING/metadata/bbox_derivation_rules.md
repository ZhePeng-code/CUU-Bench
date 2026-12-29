# T3 bbox 派生规则（统一写在数据集处理说明，不在样本中重复）

样本统一输出：`{"objects":[{"class":"<class>","bbox":[x_min,y_min,x_max,y_max]}]}`，归一化坐标范围 [0,1]。

## CAMUS（mask → bbox）
- 输入 mask：`*_gt.nii.gz`（float32，整数标签，2D 维度 `dim1=W=549, dim2=H=389`；按 `dim[1]` 为 x/列、`dim[2]` 为 y/行载入）。
- 对每个 non-background 标签值 k ∈ {1,2,3}：取 `np.where(mask==k)` 的像素坐标 (row=y, col=x)，像素作为单位方格。
- `x_min = min(col) / W`；`x_max = (max(col)+1) / W`；`y_min = min(row) / H`；`y_max = (max(row)+1) / H`；保留 6 位小数。
- 标签：1=LV_cavity，2=Myocardium，3=LA（CAMUS README §5）。
- 每个 ED/ES 单帧 × 每个出现类别 = 1 条样本；本数据中 2,000 帧均出现 1/2/3。

## EchoNet-Dynamic（描记端点 → bbox）
- 输入 `VolumeTracings.csv`：按 `(FileName, Frame)` 分组；每个 Frame 下的所有行取 4 个端点 (X1,Y1),(X2,Y2)。
- 由官方数据页说明：这些坐标对是心内膜描记（第一对为长轴方向/长度，后续为短轴径线端点），不是闭合多边形轮廓。
- `x_min = min(X)/FrameWidth`，`x_max = max(X)/FrameWidth`，`y_min = min(Y)/FrameHeight`，`y_max = max(Y)/FrameHeight`；保留 6 位小数。**端点坐标为连续像素坐标，不加 +1 像素**。
- 排除规则（数据质量）：① 描记视频不在 FileList 的视频（1 个 / 2 帧）排除；② 任一端点超出 `[0, FrameWidth] × [0, FrameHeight]` 的帧（25 帧）排除。
- 每个 (视频, Frame) = 1 条 LV_cavity 样本；不在此阶段推断 ED/ES（该语义属 T4 待核事项）。
