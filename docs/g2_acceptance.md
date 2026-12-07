# G2 正式批准与九方法版本交接记录

**状态：G2_APPROVED（项目负责人已授权）｜CORAL/v2 独立接收 PASS｜阶段 B 已结束。**

批准日期：2026-12-07。批准依据：项目负责人在对话中明确回复“批准”。负责人决策登记在 [D-015](09_decision_log.md)，不以测试中的模拟批准代替正式批准。

## 已验收的固定对象

- 仓库与合并 PR：[PR #2](https://github.com/DakerDack/sdmix-domain-generalization-course/pull/2)，合并提交 `acb2eedb2de653cfbaa3c4abf179f864f187644f`，G2 算法已审核 head `6e0ef5ea83aeb134394b6be270a7f671aaa25c8d`。
- 负责人技术审核：[CORAL 增量 G2 PASS](https://github.com/DakerDack/sdmix-domain-generalization-course/pull/2#issuecomment-7437666070)。
- 成员 B（阶段 C 执行者）独立新工作树接收：[CORAL / v2 签收](https://github.com/DakerDack/sdmix-domain-generalization-course/pull/2#issuecomment-7471521082)；其独立 [CI 47747220238](https://github.com/DakerDack/sdmix-domain-generalization-course/actions/runs/47747220238) 双向均 success。
- 原 `configs/experiments/stage_b_final.v2.json` 保留原字节，SHA256 `966e3ece9a8968d72390136fe21f810ff551b1a606aaa01aa0dcf188e8463af2`、根 `gate=G2_REVIEW_PENDING`。这是历史待审核快照，**不要直接拿它执行真实目标域评测，也不要覆盖它**。
- **正式批准使用文件**：[stage_b_final.v2.approved.json](../configs/experiments/stage_b_final.v2.approved.json)，SHA256 `9e95c468cdecf7e0ee3ba80af5309fa8d5b4ab24ccdc6131355cbb430a526264`，由原 v2 **仅将根 `gate` 改为 `G2_APPROVED`**；其余字段、三个种子、20 epoch、九方法、超参、选型、全部 11 个代码 SHA256 均逐字不变。发布该文件的提交：`a9614906d8da003cf0165c9887523d3a3a90c506`。
- 原批准文件中的 `incremental_review.status=PENDING`、`new_member_B_receipt=PENDING` 属于从原待审核快照保留下来的历史申报字段，**不代表当前真实审批状态**；当前权威状态以本次批准记录、PR 的签收评论与根 `gate=G2_APPROVED` 为准，不应为了修改历史字段而扩大正式协议 diff。

## 正式协议与防泄漏义务

- 两个迁移方向：UCI-HAR → PAMAP2；PAMAP2 → UCI-HAR。
- 九方法：`erm`、`mixup`、`semantic_mixup`、`margin_mixup`、`sdmix`、`sdmix_a`、`sdmix_b`、`sdmix_ab`、`coral`；CORAL 的 source-only `λ=1.0`，不增加 DANN。
- 统一 CPU 2 线程，20 epoch、种子 `7, 17, 27`，源验证 Macro-F1 选 checkpoint。每个方向的九方法×三种子须在**同一参考运行环境**中完成；全部历史运行及负结果保留，跨 runner 最大约 4.19 个百分点的波动原因 UNKNOWN，不得混用不同 runner 的分数构成正式比较。
- 阶段 C 在**首次正式目标域预测之前**必须审计来源、用户、标签及完整窗口数，并单独保存目标 NPZ、来源清单、用户清单及 SHA256；UCI-HAR 目标应含全部 30 名用户、10299 个有效窗口，PAMAP2 目标应含全部 8 名有效用户、7199 个窗口。当前 `predict.py` 不负责全量完整性检查，此项由 C 阶段导出与验收实现，未完成不得测试。
- 目标数据仅用于已冻结模型的**一次性正式评测与描述性分析**；不得用目标数据调参、早停、重新选择方法或做模型更新。真实目标结果与三种子正式矩阵在 G2 批准时均为 **NOT RUN**。
- 已知未完成：GPU 一致性、完整 DSADS 论文数值复现。不是 G2 拒绝项，也不得写成已完成。

## Git 里程碑与阶段 C 接力

合并和批准文件均已在 `main` 落地。**Git tag 尚未由当前接口创建**，需要有 Git 标签写入权限的执行者在最终批准记录提交后建立 `g2-method-v2-coral`（推荐名称，避免把九方法 v2 误标为原八方法 v1），并将实际指向 commit 的 SHA 记录在下一条交接评论里；任何人不得在 tag 还未核验时声称已打标签。

阶段 C 负责人 @Mikeys5s 可开始准备正式源训练任务、目标 NPZ 完整性审计及与算法解耦的分析流水线；**首次真实目标域预测必须在标签核验、目标 bundle 来源及全量完整性验收完成后执行**，使用本批准配置。阶段 C 不得修改阶段 B 算法、数据冻结协议、选型和训练超参数。最终提交与图表以 [阶段 C 任务书](../tasks/stage_C.md) 和 [G3 质量门禁](05_quality_gates.md) 为准。
