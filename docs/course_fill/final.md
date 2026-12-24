# 第 07 题论文实验终核

2026-12-24。此页接续[初审](audit.md)、[DSADS 回传](cloud_returns.md)、[USC-HAD 协议](usc68.md)及 [A10 补充](usc68_a10.md)。历史 HOLD 描述当时的权限。D-016 只开放表 4、5，未把 USC-HAD 用作独立盲测，不再保留此资格。原 G3 和 V1–V7 均未回写。

## 核对结果

[逐方向逐种子矩阵](../../artifacts/course_final/matrix.csv)包含数据指纹入口、实现、配置、选点、预算、权重 SHA256、训练日志和含混淆矩阵的评分记录。CSV 中的 acc、f1、ba 是比例，delta_pp 为本地准确率减论文该方向准确率的百分点。数据来源、预处理与脚本见上述协议、[GILE 改造](gile.md)及[初始论文清单](../paper_reproduction/README.md)。训练配置以各行 log 中实际 job 和锁定配置为准。没有把早期 100 步跑法当作完整预算。

|原文 p.13|方向 × 方法|SDMix 原表 AVG %|重建准确率 %|重建宏 F1 %|重建 BA %|原表差 pp|
|---|---:|---:|---:|---:|---:|---:|
|表 4 SHAR|4 × 9|62.03|35.93 ± 1.94|27.60|30.15|−26.10|
|表 4 DSADS|4 × 9|91.47|86.15 ± 1.02|85.82|86.15|−5.32|
|表 4 PAMAP2|4 × 9|81.50|75.36 ± 1.68|60.24|61.94|−6.14|
|表 4 USC-HAD|4 × 9|73.83|68.76 ± 0.67|64.48|68.28|−5.07|
|表 5 四库留一|4 × 8|51.57|53.23 ± 1.82|48.13|50.93|+1.66|
|表 6 DSADS 位置|5 × 8|38.32|21.99 ± 2.07|16.56|21.99|−16.33|

[全方法汇总](../../artifacts/course_final/summary.csv)先按种子等权平均方向，再对 7、17、27 求均值与样本标准差。文件 paper_direction_mean 取未进一步舍入的各方向论文读数均值，和原表印刷 AVG 可能有舍入及原表内部差异。表 4 论文 ± 为标准误。宏 F1 与 BA 固定标签全集，空支持类记零。完整表 4 每库含 DeepAll、DANN、CORAL、ANDMask、GroupDRO、RSC、Mixup、GILE、SDMix，表 5、6 按原文排除 GILE。

- 表 5 留出 UCI-HAR、DSADS、PAMAP2、USC 的 SDMix 准确率依次为 64.87%、60.00%、25.06%、62.99%。PAMAP2 对应宏 F1 只有 15.90%，论文该方向准确率为 53.65%。平均超过原表不能推导模型进步。位置、通道、躺卧代理标签、分段与人员假设均有不确定性。PAMAP2 少 441 窗，USC 躺卧比图注多 72 窗，USC 跨人计数有三组解。官方 NPY 下载历史 HTTP 409 和索引缺失见 [V7 审计](../paper_reproduction/replay_v7_audit.md)。
- 表 6 位置 0 到 4 依次为 26.61%、19.98%、24.77%、17.26%、21.33%。DeepAll 均值 30.11%。相同用户分时段的任务不能替代新用户与新位置双重留出。V7 改损失只在独立源验证平均增加 3.31 pp，九对有三对下降。详见[配对结果](../paper_reproduction/replay_v7_results.md)。课程 G3 仍采用[原表](../../artifacts/results/summary/table_main.csv)。
- [图级矩阵](../../artifacts/course_final/figures.csv)的 approximate_pct 为人工近读值。图 5a/b 从目标 0 和 USC 矩阵计算宏精确率、召回及 F1，作者聚合口径未知。图 6a/b 保留原始计数，图 6c、7a/b 由完整预算权重生成[独立投影](../../artifacts/course_final/embeddings.svg)，固定种子 7，坐标轴不能跨图对齐。图 8a/b/c/f 四项齐，8d/e 各缺单独 Semantic 一列，合计六条种子级 NOT_RUN。D-016 限于 68 个主表单元，未追加新消融。图 9 的方向假设、固定点和图 10 的同分布取样见初审。图 1–4 是说明性图示和未披露的示例，无法逐点复刻。主表 216/216 为完整预算近似对照，不能宣称整篇精确复现。

## 验收与复算

1. [全运行索引](../../artifacts/course_final/runs.csv)共 786 项，含复用 12 项。新增 774 项共 11,459,586 个训练批次，GILE 每批两次优化器更新。主表 648 项，另 138 项用于图级对照。传统 CNN 为 150 轮等价预算，GILE 为 100 轮源验证选点。历史近似训练另计。
2. [评分锁](../../artifacts/usc68/locked.json)绑定 204 项、清单、评分脚本和回传 ZIP。最终包 644 个文件条目 CRC 通过，192 项 CPU 的 train.json 和 best.pt 与首次部分包一致。保留 [CPU 中断日志](../../artifacts/usc68/usc68.log.txt)、[重跑日志](../../artifacts/usc68/a10.log.txt)、[运行环境和事件](../../artifacts/usc68/events.json)及[完整训练轨迹](../../artifacts/usc68/training.jsonl)。12 个 GILE 在 A10 从头开始，未拼接 CPU 部分轮次。192 个 CNN 共 5,241,456 批，12 个 GILE 共 302,400 批。评分在全量锁定后执行，目标未参与选点。
3. 项目根目录用 Python 3.13 运行 `python scripts/verify_course_final.py`，无训练、无原始数据依赖。检查历史训练摘要、每个源验证最佳点、矩阵、三种子、图级关联及导出一致性。附加 `--archive <本机完整回传ZIP>` 还需所有本地旧权重，核对两批权重字节。首次导出用 `--write`，同名产物只校验。测试用 `python -m unittest discover -s tests/course_sprint -p test_final_tables.py`。
4. 重建训练另需授权的公开基准和上游依赖，见各协议。原始数据、私有运行缓存、第三方 GILE 源文件与模型不公开。旧环境复跑可能有数值漂移。对全量历史产物的检查须在原工作区执行。
