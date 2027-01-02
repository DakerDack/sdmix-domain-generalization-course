# 源码状态与入口

当前为课程报告定稿和交付。G1 数据协议、G2 算法配置与 G3 正式双向评测已经完成；论文主表及图 8d/8e 补全、FS1、TC1 和 G3 Replay V2 的 24 次 50 轮有限对照均已有归档。技术实验已经收官。

- `src/data/`、`src/baselines/`：按用户分组的数据处理、训练集统计量和传统基线。
- `src/models/`、`src/algorithms/`、`src/training/`：课程模型、SDMix、组件及扩展、源训练和冻结推理接口。
- `analysis/`：正式评分、统计与适配对照；论文重建入口及扩展研究另按各批次配置保存。

先读[提交源码说明](../提交源码说明.md)和[统一复现指南](../docs/course_delivery_v7/reproduction.md)。离线复算不需要原始数据、Git 或模型；完整训练的依赖和外部资源分别列明。

正式课程结果见[阶段 C 交接](../docs/handoff_C.md)。原作者近似复现、课程正式实验与扩展结果分别报告；旧阶段 B 说明中的“待审核”是当时状态，当前批准配置为 `configs/experiments/stage_b_final.v2.approved.json`。
