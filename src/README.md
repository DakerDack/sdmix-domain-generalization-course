# 源码状态

**阶段 A 已实现并完成独立复现，G1 已获负责人正式批准（2026-12-04），冻结版本为 `g1-data-v1`。** `src/data/` 提供真实数据获取、审计与源域加载，`src/baselines/` 提供源域 Random Forest。阶段 B 已实现 ERM/Mixup/SDMix、稳健半径与域/类别配对扩展及统一训练/冻结推理接口，源域预实验已运行，G2 待审核；正式目标评测为 **NOT RUN**。入口见 [A 交接](../docs/handoff_A.md)、[G1 验收](../docs/g1_acceptance.md)和 [B 交接](../docs/handoff_B.md)。

阶段 A 在 `src/data/`、`src/baselines/` 开发；阶段 B 在 `src/models/`、`src/algorithms/`、`src/training/` 开发；阶段 C 只调用冻结接口运行正式实验。
