# 源码状态

**阶段 A 已实现并完成独立复现，G1 已获负责人正式批准（2026-12-04），冻结版本为 `g1-data-v1`。** `src/data/` 提供真实数据获取、审计与源域加载，`src/baselines/` 提供源域 Random Forest。SDMix 主训练、团队扩展和正式目标域评测仍为 **NOT IMPLEMENTED**。复现入口见 `docs/handoff_A.md` 和 `docs/g1_acceptance.md`。

阶段 A 在 `src/data/`、`src/baselines/` 开发；阶段 B 在 `src/models/`、`src/algorithms/`、`src/training/` 开发；阶段 C 只调用冻结接口运行正式实验。
