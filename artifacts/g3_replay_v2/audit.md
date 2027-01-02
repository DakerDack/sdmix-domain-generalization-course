# G3 Replay V2：50 Epoch有限预算对照结果

**24/24次训练均从头初始化并跑满50轮；未缩减预算、未提前停止。** 本轮只比较ERM和原版SDMix、两个方向、7/17/27三个种子、恒定LR与第26轮降至0.0001。不替换G3正式结果；目标评测属于已观察目标上的探索性追踪，不能称独立盲测。

- 事前方案：[plan.json](plan.json)，SHA256 `e65b58e02ed202a8b50a59d1ddc344d4b4580e59cbb1f2e42e3c2de80f99144b`。
- 训练完成后冻结：[evaluation_freeze.json](evaluation_freeze.json)，SHA256 `aaa945bcec261fc125a190cc5bb78a289f9231e9031c63e62d003e5e23210942`。
- 共1,200条逐轮指标、1,200份独立epoch checkpoint、144个事前指定选点别名；最终统一评测103个去重的run/epoch，不按目标结果选择任何模型。
- 全部原始代码/数据协议保持不变；训练数据来自方向专属源缓存，目标输入在全24项完成并冻结后才导出。
- 源数据压缩包SHA、实际使用的解压文件ZIP CRC/SHA、源训练/验证人群、归一化与旧G3记录全部核对；模型26,118参数，CPU每worker2线程。
- 首项单路完整50轮并验证全部权重后，调度最多2路，并根据可用内存限制第二路启动。

## 主要结果：同轨迹前20轮最佳与前50轮最佳

所有表格均为三种子均值±样本标准差，单位为%。20轮参照来自本轮前20轮源验证最佳；并非历史Linux运行或终轮20权重。两种LR在前25轮模型张量逐epoch完全相同，确认配对。best50可选择更多checkpoint，因此源验证最大值非下降有选择机会因素，不是独立泛化保证。

|方向|方法|LR|源F1 20→50|目标F1 20→50|目标配对变化pp|
|---|---|---|---|---|---|
|UCI-HAR -> PAMAP2|ERM|constant|92.18±0.68 → 92.29±0.60|8.57±3.88 → 10.02±3.13|+1.45±2.51|
|UCI-HAR -> PAMAP2|ERM|step25|92.18±0.68 → 92.18±0.68|8.57±3.88 → 8.57±3.88|+0.00±0.00|
|UCI-HAR -> PAMAP2|SDMIX|constant|90.83±0.51 → 91.74±1.08|18.38±5.74 → 18.19±8.02|-0.19±3.81|
|UCI-HAR -> PAMAP2|SDMIX|step25|90.83±0.51 → 91.21±0.85|18.38±5.74 → 18.16±5.59|-0.22±0.20|
|PAMAP2 -> UCI-HAR|ERM|constant|76.33±1.21 → 76.57±0.94|2.25±0.26 → 2.96±1.41|+0.71±1.23|
|PAMAP2 -> UCI-HAR|ERM|step25|76.33±1.21 → 76.33±1.21|2.25±0.26 → 2.25±0.26|+0.00±0.00|
|PAMAP2 -> UCI-HAR|SDMIX|constant|77.46±0.83 → 78.69±2.01|4.84±3.36 → 6.25±3.35|+1.41±3.23|
|PAMAP2 -> UCI-HAR|SDMIX|step25|77.46±0.83 → 78.47±1.89|4.84±3.36 → 6.29±3.60|+1.46±2.85|

## 全部种子与最佳轮次

|方向|方法|LR|种子|最佳轮次20/25/50|源F1增量pp|目标F1增量pp|末10轮源F1 SD(pp)|
|---|---|---|---|---|---|---|---|
|UCI-HAR -> PAMAP2|erm|constant|7|12/12/12|+0.000|+0.000|0.464|
|UCI-HAR -> PAMAP2|erm|step25|7|12/12/12|+0.000|+0.000|0.302|
|UCI-HAR -> PAMAP2|erm|constant|17|14/14/35|+0.347|+4.353|1.043|
|UCI-HAR -> PAMAP2|erm|step25|17|14/14/14|+0.000|+0.000|0.146|
|UCI-HAR -> PAMAP2|erm|constant|27|16/16/16|+0.000|+0.000|0.724|
|UCI-HAR -> PAMAP2|erm|step25|27|16/16/16|+0.000|+0.000|0.323|
|UCI-HAR -> PAMAP2|sdmix|constant|7|20/25/49|+0.695|+3.523|2.102|
|UCI-HAR -> PAMAP2|sdmix|step25|7|20/25/47|+0.744|-0.284|1.085|
|UCI-HAR -> PAMAP2|sdmix|constant|17|16/16/16|+0.000|+0.000|2.201|
|UCI-HAR -> PAMAP2|sdmix|step25|17|16/16/16|+0.000|+0.000|1.448|
|UCI-HAR -> PAMAP2|sdmix|constant|27|19/19/50|+2.036|-4.085|4.385|
|UCI-HAR -> PAMAP2|sdmix|step25|27|19/19/37|+0.398|-0.379|0.842|
|PAMAP2 -> UCI-HAR|erm|constant|7|12/12/12|+0.000|+0.000|1.659|
|PAMAP2 -> UCI-HAR|erm|step25|7|12/12/12|+0.000|+0.000|0.858|
|PAMAP2 -> UCI-HAR|erm|constant|17|1/1/1|+0.000|+0.000|2.425|
|PAMAP2 -> UCI-HAR|erm|step25|17|1/1/1|+0.000|+0.000|0.400|
|PAMAP2 -> UCI-HAR|erm|constant|27|7/7/48|+0.735|+2.134|1.673|
|PAMAP2 -> UCI-HAR|erm|step25|27|7/7/7|+0.000|+0.000|0.517|
|PAMAP2 -> UCI-HAR|sdmix|constant|7|17/17/35|+0.159|-0.866|1.475|
|PAMAP2 -> UCI-HAR|sdmix|step25|7|17/17/38|+2.117|+4.743|1.023|
|PAMAP2 -> UCI-HAR|sdmix|constant|17|4/4/43|+3.541|+5.108|3.371|
|PAMAP2 -> UCI-HAR|sdmix|step25|17|4/4/36|+0.924|-0.377|0.349|
|PAMAP2 -> UCI-HAR|sdmix|constant|27|19/19/19|+0.000|+0.000|1.959|
|PAMAP2 -> UCI-HAR|sdmix|step25|27|19/19/19|+0.000|+0.000|0.717|

## 学习率衰减的配对影响

|方向|方法|源F1 Step−Const(pp)|目标F1 Step−Const(pp)|末10轮源F1 SD Const→Step(pp)|目标三种子变化pp|
|---|---|---|---|---|---|
|UCI-HAR -> PAMAP2|ERM|-0.116±0.200|-1.451±2.513|0.744→0.257|+0.00/-4.35/+0.00|
|UCI-HAR -> PAMAP2|SDMIX|-0.530±0.960|-0.034±3.757|2.896→1.125|-3.81/+0.00/+3.71|
|PAMAP2 -> UCI-HAR|ERM|-0.245±0.425|-0.711±1.232|1.919→0.591|+0.00/+0.00/-2.13|
|PAMAP2 -> UCI-HAR|SDMIX|-0.219±2.296|+0.041±5.547|2.268→0.696|+5.61/-5.48/+0.00|

末10轮SD衡量同一个种子的epoch波动；主表三种子SD衡量种子间波动，二者不能混用。paired.csv保留Accuracy/Macro-F1/Balanced Accuracy逐种子变化，aggregate.csv含所有均值与SD。

### 验证交叉熵是否收敛

下表为逐轮源验证CE的区间均值，再对三个种子等权平均；不参与任何选点。两个方法训练目标不同，不能拿训练loss绝对数值跨方法排名。SDMix的训练margin目标下降时，验证CE仍可能上升，说明F1局部提高不等于概率损失/置信度已经改善。

|方向|方法|LR|源验证CE 15–20轮→41–50轮|
|---|---|---|---|
|UCI-HAR -> PAMAP2|erm|constant|0.4041→0.4105|
|UCI-HAR -> PAMAP2|erm|step25|0.4041→0.3962|
|UCI-HAR -> PAMAP2|sdmix|constant|0.7588→0.9180|
|UCI-HAR -> PAMAP2|sdmix|step25|0.7588→0.8454|
|PAMAP2 -> UCI-HAR|erm|constant|0.6865→0.7908|
|PAMAP2 -> UCI-HAR|erm|step25|0.6865→0.6994|
|PAMAP2 -> UCI-HAR|sdmix|constant|0.9067→1.0039|
|PAMAP2 -> UCI-HAR|sdmix|step25|0.9067→0.9979|

## 50轮预算选中模型的完整目标指标

|方向|方法|LR|Accuracy %|Macro-F1 %|Balanced Accuracy %|
|---|---|---|---|---|---|
|UCI-HAR -> PAMAP2|erm|constant|21.53±1.34|10.02±3.13|18.95±2.05|
|UCI-HAR -> PAMAP2|erm|step25|20.98±1.64|8.57±3.88|18.12±2.51|
|UCI-HAR -> PAMAP2|sdmix|constant|29.30±7.58|18.19±8.02|26.13±7.65|
|UCI-HAR -> PAMAP2|sdmix|step25|28.33±4.37|18.16±5.59|25.73±4.60|
|PAMAP2 -> UCI-HAR|erm|constant|7.07±0.75|2.96±1.41|6.37±0.83|
|PAMAP2 -> UCI-HAR|erm|step25|7.07±0.74|2.25±0.26|6.25±0.66|
|PAMAP2 -> UCI-HAR|sdmix|constant|11.57±3.37|6.25±3.35|10.84±3.54|
|PAMAP2 -> UCI-HAR|sdmix|step25|11.17±3.76|6.29±3.60|10.49±3.91|

## 对训练预算的敏感性：ERM与SDMix

|方向|LR|ERM源F1预算收益pp|SDMix源F1预算收益pp|ERM目标F1预算变化pp|SDMix目标F1预算变化pp|
|---|---|---|---|---|---|
|UCI-HAR -> PAMAP2|constant|+0.116|+0.910|+1.451|-0.187|
|UCI-HAR -> PAMAP2|step25|+0.000|+0.381|+0.000|-0.221|
|PAMAP2 -> UCI-HAR|constant|+0.245|+1.233|+0.711|+1.414|
|PAMAP2 -> UCI-HAR|step25|+0.000|+1.014|+0.000|+1.455|

24组配对中，源验证最佳值提高10组，其中目标F1提高5组、降低5组。这是固定配对结果的描述，不是24个独立人群或因果效应估计；两LR方案共享前25轮参照。

## 静态类别、类别塌缩与方向差异

|方向|方法|LR|目标坐/站/躺召回均值%|任一类别召回<5%的运行数/3|
|---|---|---|---|---|
|UCI-HAR -> PAMAP2|erm|constant|0.00/0.00/97.44|3|
|UCI-HAR -> PAMAP2|erm|step25|0.00/0.00/97.44|3|
|UCI-HAR -> PAMAP2|sdmix|constant|0.00/0.00/97.40|3|
|UCI-HAR -> PAMAP2|sdmix|step25|0.00/0.00/97.12|3|
|PAMAP2 -> UCI-HAR|erm|constant|0.00/0.00/34.62|3|
|PAMAP2 -> UCI-HAR|erm|step25|0.00/0.00/37.36|3|
|PAMAP2 -> UCI-HAR|sdmix|constant|11.91/0.00/39.93|3|
|PAMAP2 -> UCI-HAR|sdmix|step25|6.49/0.00/40.83|3|

每类真实计数、指标、逐受试者结果均在target_results/；target_confusions.csv为6个事前别名的原始计数，别名可能指向同一权重，不能当独立评测样本。curves/中两方向各含12个模型的最终混淆矩阵，不隐藏失败种子。

## 历史G3与本轮前20轮的数值一致性

|方向|方法|新前20轮最佳−旧G3源F1(pp)，7/17/27|
|---|---|---|
|UCI-HAR -> PAMAP2|ERM|+0.200/+0.328/+0.156|
|UCI-HAR -> PAMAP2|SDMIX|-0.531/+1.113/-0.418|
|PAMAP2 -> UCI-HAR|ERM|-0.457/+0.000/+0.001|
|PAMAP2 -> UCI-HAR|SDMIX|+0.438/-2.686/-1.369|

本轮为Windows/Python3.13.3，历史正式run为Linux/Python3.13.7；依赖版本和算法保持一致不代表不同CPU后端逐位一致。因此不把新结果减历史目标分数作为训练预算的单因素收益；主要比较采用新运行内部配对。

### 目标NPZ容器指纹差异已定位

本轮导出的两个NPZ文件SHA与历史G3不同。检查ZIP中心目录后，**只在内存中把4个成员的ZIP创建系统标志从Windows(0)改为Unix(3)，就分别得到与历史G3完全相同的整个NPZ SHA256**。因此差异仅为容器的操作系统标志，信号、标签、受试者标识、数组顺序和其余文件字节相同。原输入文件没有改写，也没有重新评测。证据见target_container_diagnosis.json，复查入口diagnose_container.py。

## 完整性与限制

- 原始训练目标：ERM普通CE；SDMix保持原语义半径与large-margin损失，可能负值。验证CE是新增统一诊断，不反向传播、不改变模型选择。
- 全部运行记录实际LR：1–25轮两组同0.001，26–50轮Step组0.0001、恒定组0.001；无warmup、无early stopping。
- 每轮保存模型、Adam、scheduler、Python/NumPy/Torch与混合/顺序RNG；源验证只按Macro-F1首次最高选点。
- 保存完整日志、配置、每轮CSV/JSONL、全部权重和SHA；工程失败及限制见engineering_notes.md；没有删除失败实验。
- 训练源码SHA与方案冻结；所有历史受保护文件在最终逐项比对。Git HEAD未作为已提交的新训练代码冒充，新增入口用独立文件SHA定位。
- 本轮不更新报告、PPT或个人包；不研究其他模型或数据，不自动进入100/150轮。
- 只有三个种子、同一源验证组；源最佳提高与目标提高不能确证因果或泛化到新设备。已观察目标仅供预定结果描述。

## 是否继续100/150轮

建议仅依据事前固定的源域规则，**不读取目标指标决定下一轮**。详细判据与各组结果见recommendation.md和source_only_recommendation_gate.csv。即使某组满足，也只可提出新申请，不能在本轮自动继续。

## 最终验收

[verification_final.json](verification_final.json)：PASS。逐一安全加载1,200份权重、重算张量SHA及源/目标指标；确认60,600次更新，2845个既有文件字节未变。保留1次零更新初始化失败，补记1个由已冻结完整result证明的完成事件；详情见engineering_notes.md。训练、冻结、统一评测时间顺序已核实，未启动后续训练。
