# 报告增补 G3的20轮与50轮训练对照

**50轮补足了部分源验证收益，降低后期学习率减小了波动，但跨设备类别塌缩没有解决。** 本轮为有限预算诊断，不是新模型或实质算法创新。答辩已由负责人确认完成，当前只整理报告与提交材料，不再训练、改PPT或扩展搜索。

## 实验口径

ERM与原版SDMix，两个方向，种子7/17/27，恒定与StepLR两策略共24次，每次从头训练50轮。Adam、0.001初始LR、batch128、weight decay0.0005、26,118参数网络及G1划分、预处理保持原样。Step组第1–25轮0.001，第26–50轮0.0001，无warmup和提前停止。

每轮源验证计算CE、Accuracy、Macro-F1、Balanced Accuracy，唯一选点指标为Macro-F1，同分取更早轮次。对照使用同一新轨迹前20轮/前50轮的源验证最佳，不拿“终轮20”与“最佳50”混比。两策略前25轮模型权重、损失与验证CE完全一致，50轮的遍历及混合随机流一致。

所有模型冻结后统一计分。目标在历史已被观察，本轮仅是探索性追踪，不是独立盲测。**G3正式SDMix宏F1仍为19.82%和6.08%，不重算、不替换。**

## 目标Macro-F1

均值±样本SD，单位为%，三个种子均保留：

|方向|方法|新轨迹前20轮最佳|50轮恒定LR|50轮衰减LR|
|---|---|---:|---:|---:|
|UCI→PAMAP2|ERM|8.57±3.88|10.02±3.13|8.57±3.88|
|UCI→PAMAP2|SDMix|18.38±5.74|18.19±8.02|18.16±5.59|
|PAMAP2→UCI|ERM|2.25±0.26|2.96±1.41|2.25±0.26|
|PAMAP2→UCI|SDMix|4.84±3.36|6.25±3.35|6.29±3.60|

SDMix的平均最佳源验证F1增益约0.38–1.23个百分点，比ERM更敏感。增加可选checkpoint本身使验证最大值更容易提高，不能据此证明泛化。源验证提高的10组配对中，目标F1恰好5组提高、5组下降。反向SDMix约1.4pp的平均目标收益也没有覆盖全部种子。

## 学习率衰减改善了什么

下表为每种子41–50轮源验证F1的SD，再对三种子取均值，单位为百分点。它不是种子间SD，也不是目标不确定性。

|方向|方法|恒定LR|衰减LR|
|---|---|---:|---:|
|UCI→PAMAP2|ERM|0.744|0.257|
|UCI→PAMAP2|SDMix|2.896|1.125|
|PAMAP2→UCI|ERM|1.919|0.591|
|PAMAP2→UCI|SDMix|2.268|0.696|

12组配对的末段波动均下降，但最佳源验证和目标成绩没有一致提高。SDMix的margin训练目标下降时，普通验证CE仍可能上升，不能把较平滑的F1曲线认作概率损失已经收敛。

正向各组的坐、站召回仍为0；反向站立召回也仍为0。反向SDMix的坐姿平均召回在恒定/衰减下为11.91%/6.49%。**类别塌缩未解决，没有稳定的跨设备性能突破。** 8组组合均未通过事前源域继续预算门禁，不建议100或150轮。

## 报告与提交包

三份匿名Word审阅稿仅增补共享实验附录，表47–49与图补1–2说明以上结论。原32页、G3表、个人贡献与工具使用文字保持原有内容。三人仍须独立组织文字、核实参与和本人信息；不能把匿名稿或仅换封面的版本直接提交。PPT保留已汇报版本，不加入本轮研究页。

本地新版候选在private/第07题提交候选-G3ReplayV2，按通知保留“大报告.pdf”“演讲PPT.pptx”“项目源码/”三项根结构，包名仍待本人学号与姓名确认。个人PDF和压缩包不公开上传。

## 证据与离线复核

- [事前方案](../../artifacts/g3_replay_v2/plan.json)、[计分前冻结](../../artifacts/g3_replay_v2/evaluation_freeze.json)、[完整审计](../../artifacts/g3_replay_v2/audit.md)。
- [24项汇总](../../artifacts/g3_replay_v2/summary.csv)、[1,200条逐轮记录](../../artifacts/g3_replay_v2/metrics.csv)、[逐种子配对](../../artifacts/g3_replay_v2/paired.csv)、[Accuracy/F1/BA聚合](../../artifacts/g3_replay_v2/aggregate.csv)。
- [报告结果图](../../artifacts/g3_replay_v2/report_figures/budget_comparison.png)、[学习率稳定性图](../../artifacts/g3_replay_v2/report_figures/lr_stability.png)。
- [公开证据入口](../../artifacts/g3_replay_v2/README.md)、[本机验收](../../artifacts/g3_replay_v2/verification_final.json)与[负结果和工程失败](../../artifacts/g3_replay_v2/engineering_notes.md)。本轮1次初始化失败发生于0更新，已保留；另有1个完成事件从已冻结完整结果补记，没有伪造时间。
- 目标NPZ与历史G3只差4个ZIP操作系统标志字节；内存中仅规范这4字节就恢复历史SHA，证明数组及其余数据相同，见[容器核查](../../artifacts/g3_replay_v2/target_container_diagnosis.json)。原NPZ未改写。

在项目源码根目录运行`python -B scripts/verify_g3_replay_v2_public.py`，只重算既有记录，不导入Torch、数据或重新评测。
