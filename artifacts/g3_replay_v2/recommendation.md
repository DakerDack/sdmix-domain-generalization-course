# 100/150 Epoch建议：源域事前门禁

本文件的门禁计算只使用源验证F1、源静态类别召回与最后10轮源趋势。目标结果不参与建议。

事前条件必须同时满足：三种子平均best50−best20源F1≥1pp；至少2/3种子改善；源验证坐/站/躺任一类平均召回不下降超过5pp；三种子41–50轮的9间隔线性拟合源F1变化均≥0.5pp。

|方向|方法|LR|源F1增量pp|改善种子|最差静态召回变化pp|末10轮三种子均仍改善|通过|
|---|---|---|---|---|---|---|---|
|UCI-HAR -> PAMAP2|erm|constant|0.116|1|-1.561|False|False|
|UCI-HAR -> PAMAP2|erm|step25|0.000|0|0.000|False|False|
|UCI-HAR -> PAMAP2|sdmix|constant|0.910|2|-4.752|False|False|
|UCI-HAR -> PAMAP2|sdmix|step25|0.381|2|-4.261|False|False|
|PAMAP2 -> UCI-HAR|erm|constant|0.245|1|-1.099|False|False|
|PAMAP2 -> UCI-HAR|erm|step25|0.000|0|0.000|False|False|
|PAMAP2 -> UCI-HAR|sdmix|constant|1.233|2|-10.989|False|False|
|PAMAP2 -> UCI-HAR|sdmix|step25|1.014|2|-8.547|False|False|

所有组均未通过完整门禁；不建议延长到100或150轮。

最佳源验证分数随候选轮次数增加具有选择机会优势；这不是独立验证收益。150轮缺乏本轮之外的独立预算证据。实验已完成并停止，不扩大搜索。
