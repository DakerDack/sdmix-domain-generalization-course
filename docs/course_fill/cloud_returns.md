# DSADS 两个离线包回传核验 · 2026-12-24

对应基准 `8e4af218255f43f91152b7d67833934eec6e4c54`。本次只核对 IID、scan、position 三组。USC68 单独验收。原始包与日志保存在本机 `.tools/cloud_course/inbox`，权重保存在 `.tools/course_fill/<id>/best.pt`。

|组|任务数|更新次数|源验证重算一致|评分状态|
|---|---:|---:|---:|---|
|[IID](../../artifacts/course_fill/iid_cloud.json)|36|113,841|36|[已锁定计分](../../artifacts/course_fill/iid_scores.jsonl)，每次 1,824 个样本|
|[scan](../../artifacts/course_fill/scan_cloud.json)|51|436,101|51|[已锁定计分](../../artifacts/course_fill/scan_scores.jsonl)，每次 2,280 个样本|
|[position 云端](../../artifacts/course_fill/position_cloud.json)|108|2,462,508|108|已与本机 27 份合并，[135 项锁定计分](../../artifacts/course_fill/position_scores.jsonl)|

三份 ZIP 的 CRC、日志末尾 SHA256 和原始包任务清单一致。195 个不同 ID、195 个不同权重哈希，合计 3,012,450 步。未见失败文件。逐份核对配置、方向、种子、更新序列、源验证等权准确率第一次最高点、标准化统计、权重形状与参数量。用本机 Windows CPU 对云端 Linux 最优权重重新推理，源验证准确率最大绝对差为 0。核对范围不含从零重新训练。scan 日志为 32 路，原包调度上限为 5，回传中没有实际提并行后的启动脚本，无法独立核实其逐字差异。

[图 9 和 10 的三种子汇总](../../artifacts/course_fill/fig9_10_cloud_audit.csv) 按 [figures.csv](../../artifacts/course_fill/figures.csv) 关联，含先前 person 组的共享对照。每个种子先平均对应任务，再计算三种子均值与样本标准差。已从混淆矩阵独立复算 Accuracy、Macro-F1、BA 和逐类召回。图 10 全量设置 SDMix 为 98.70%，DeepAll 为 98.85%，仅代表同分布结果。图 9d 四方向等权准确率 avg-cos 85.07%、avg-L1 86.84%、max-L2 86.15%。这些点仅用于已注册的敏感性分析，不用于重选参数。各项均为近似复现。

核验入口为 `python -B scripts/verify_course_returns.py`，需原私有包解压目录及对应回传文件。IID 和 scan 的首次计分使用 `python -B scripts/score_course_fill.py iid` 及 `python -B scripts/score_course_fill.py scan`。位置组本机 27/27 全部完成后执行 `python -B scripts/verify_course_returns.py position`，确认 LOCKED position 135 再执行 `python -B scripts/score_course_fill.py position`。计分文件均已生成。三块锁定后运行 `python -B scripts/check_course_fill.py`，补全队列 582 条含 12 条复用记录，校验通过。该队列不含独立 USC68 补充计划。

[跨位置汇总](../../artifacts/course_fill/summary.csv)按各种子先平均五方向，再计算三种子样本标准差。SDMix Accuracy 21.99% ± 2.07 pp、Macro-F1 16.56% ± 1.25 pp，DeepAll 分别为 30.11% ± 0.20 pp、26.27% ± 0.33 pp。未见平均收益。各方向同机配对，位置 0 与其余位置的运行平台不同。属于近似复现，不替代 G3。
