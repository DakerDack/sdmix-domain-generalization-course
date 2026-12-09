# B阶段固定矩阵结果

训练前冻结8e870e0；执行代码c215a8a。24次正式源训练、2次一轮smoke、24次统一目标评估已真实完成，无失败训练或额外种子。所有训练完成并逐一核验checkpoint SHA后才执行评价。原始权重留在.tools/course_sprint/fits；公开记录为artifacts/course_sprint/fits、smoke、evaluations，保留逐轮历史、类别、受试者、资源、SHA及完整训练日志。原运行CRLF字节SHA与公开LF归档SHA分开保留。

**没有达到预注册的双向可靠增益门禁；到此停止技术搜索。** 此处均为已见数据的事后新协议探索，不能改写G3或声称新的独立盲测。

|方向|方法|受试者等权Macro-F1 ± 跨种子样本SD %|总体窗口Macro-F1 ± SD %|
|---|---|---:|---:|
|DSADS→PAMAP2|ERM|17.31 ± 3.71|17.42 ± 3.58|
||Mixup|22.41 ± 5.39|23.51 ± 6.66|
||SDMix|25.92 ± 9.62|27.69 ± 9.23|
||CORAL|16.77 ± 1.29|16.90 ± 1.38|
|PAMAP2→DSADS|ERM|4.76 ± 0.00|4.76 ± 0.00|
||Mixup|4.76 ± 0.00|4.76 ± 0.00|
||SDMix|3.70 ± 1.37|3.77 ± 1.30|
||CORAL|4.50 ± 0.55|4.52 ± 0.50|

DSADS→PAM受试者等权SDMix−ERM +8.619pp，描述性受试者bootstrap95% CI[4.780,12.102]pp，3/3种子正向，但每类召回门禁失败；SDMix−Mixup +3.513pp、CI[-0.656,6.937]pp，2/3种子正向。反向SDMix−ERM为-1.067pp。不能把单方向相对ERM的正差称为稳定跨设备突破。CI条件于固定三种子，不包含新种子/新任务不确定性，未多重比较校正。

重生成：`python -m src.course_sprint.summarize`，只读公开JSON，不访问真实数据或训练。机器结论见[exploratory_summary.json](../../artifacts/course_sprint/exploratory_summary.json)。两个方向各8位评价人；DSADS的60段不是60独立受试者。

训练命令：`python -m src.course_sprint.run prepare`、`... run smoke`、`... run train`、`... run evaluate`。先从合法原包依配置指纹准备.tools中的源文件；prepare拒绝覆盖、train拒绝脏工作树、evaluate拒绝缺少全部24个源checkpoint或覆盖原评价目录。旧G1、G2、G3及PR8全部结果未修改。G1引擎的旧方向字符串仅作明确记录的内部接口别名，真实数据来源与方向以本版sprint.json/evaluation为准。
