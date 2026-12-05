# 阶段 B 补充任务：source-only CORAL（Codex 执行提示词）

> 执行者：阶段 B 负责人及其 Codex；此文件是可直接交给 Codex 的执行指令，不代表已经完成。  
> 审核依据：[PR #2](https://github.com/DakerDack/sdmix-domain-generalization-course/pull/2)、[阶段 C 范围确认与负责人决定](https://github.com/DakerDack/sdmix-domain-generalization-course/pull/2#issuecomment-7435733074)。  
> 原 B 技术接收版本：`ae752e0136aff536765c419e9fcc30f612ed8999`。原版本的技术审核和接收证据必须保留。  
> 当前禁止事项：不得合并 PR #2、创建 G2 标签、改为 `G2_APPROVED` 或读取真实目标测试域。

## 复制给 Codex 的指令

请继续处理当前仓库的**阶段 B 补充 CORAL 基线**，不要执行阶段 C。

仓库：`DakerDack/sdmix-domain-generalization-course`  
现有 PR：[PR #2](https://github.com/DakerDack/sdmix-domain-generalization-course/pull/2)  
工作分支：`codex/stage-b-method`  
接管基线：`ae752e0136aff536765c419e9fcc30f612ed8999`

### 一、先审查，不重复造轮子

1. 检查仓库、分支与 Git 工作树状态；若远端已有新的阶段 B 提交，应在保留修改的前提下继续，不能强制重置或覆盖他人工作。
2. 完整阅读 `AGENTS.md`、`tasks/stage_B.md`、`docs/02_data_protocol.md`、`docs/05_quality_gates.md`、`docs/06_handoff_process.md`、`docs/method_spec.md`、`docs/handoff_B.md`、`configs/experiments/stage_b_final.v1.json`，检查 `src/algorithms/sdmix.py`、`src/training/run.py`、`src/training/predict.py` 和相关测试。
3. 阅读 PR #2 最新评论，注意阶段 C 负责人已独立签收原 B 科学实现、但负责人新增了第 9 个 source-only CORAL 对照。因此**原独立接收仍有效，但新增内容需要增量 G2 再验收**。
4. 先盘点方法命名、模型特征接口、加载域 ID、随机性、模型选择、权重与结果文件契约，确保 CORAL 以最少改动接入，不破坏 8 个已有方法。

### 二、实现第 9 个方法：source-only CORAL

1. 为统一方法接口增加 `coral`（建议 ERM 分类损失 + 源训练域间特征协方差对齐正则项）。在 `docs/method_spec.md` 给出明确数学定义，包括每个域的特征协方差、两域间 Frobenius 范数平方、归一化因子、多源域聚合、损失权重。
2. **只在源训练域内部**计算域对齐项：按 G1 冻结的用户/域 ID 分组。绝不可访问目标域特征、无标签输入或标签；不得把源验证用户用于 CORAL 的协方差估计或梯度更新。
3. 保持现有 CNN/ERM 骨干、训练和源验证协议（20 epoch、batch=128、种子 7/17/27、源验证 Macro-F1 选择 checkpoint）与其他方法可比。对齐权重须在目标解封前预声明并固定；如必须比较候选权重，范围及选择规则只根据源验证决定，并记录完整负结果。
4. 对域内可用样本少于 2 个、batch 中不足 2 个有效源域、奇异协方差、非有限值及空分组给出明确、可测试的处理规则。正则必须可反向传播，且不能为方便 CORAL 单独增加训练轮数、不同模型参数规模或目标信息依赖。
5. 新增 `tests/algorithms/` 单元与集成测试：CORAL 公式数值；协方差平移不变性；同协方差惩罚近零；不同协方差惩罚为正；梯度有限且非零；缺/小域行为；训练接口及源域隔离；训练预算与旧方法保持一致。依据实际实现补足必要的测试，不要伪造通过结果。

### 三、跑真实源域预实验并增量冻结

1. 在**冻结的源域 G1 数据与用户切分**上做两个方向的实际 CORAL 最小 smoke 与 5 epoch 源验证预实验。保留日志、随机种子、每轮源验证分数、训练耗时、依赖及数据/代码哈希；失败就报告失败。不要用 `uci_har_to_pamap2` 方向的 PAMAP2 作为训练输入，反之亦然。
2. 既有 8 种方法及 A/B/AB 的历史日志、失败证据、方法选择结果全部保留。不得因 CORAL 的源验证表现重新挑选团队创新方法。
3. **不要原地覆盖原 `configs/experiments/stage_b_final.v1.json`**。新增一个显式版本的 9 方法冻结候选配置（例如 `stage_b_final.v2.json`），保留原 v1 的全部历史字段、种子、20 epoch、评估契约，只增加 `coral` 及事先声明的 CORAL 权重/必要元数据。新配置仍设 `gate=G2_REVIEW_PENDING`；不得自行改为批准。记录旧/新配置 SHA256、全部冻结代码 SHA256、受影响的流程兼容性。
4. 检查现有 `predict.py` 的门禁仍在读取 checkpoint/目标 NPZ 前拒绝 pending；适配新配置时不能削弱 `FROZEN` + `G2_APPROVED` 两重限制。
5. 更新 `docs/method_spec.md`、`docs/handoff_B.md` 或增量补充记录，交代 CORAL 的实现、预算、源验证结果、与 ERM/SDMix 的可比性、失败项和局限。

### 四、增量 G2 验收

1. 在可用环境中真实运行 G0 scaffold 与单测、G1 20 项数据测试、全部 G2 相关算法/门禁测试；确保新方法的 smoke 和可重复运行命令可核对。GPU 不可用时保留 SKIP，绝不写成 PASS。
2. 核验 G1 冻结内容未改变：`src/data/`、`src/baselines/`、`configs/data/` 和 G1 验收证据必须与 `g1-data-v1` 保持一致。
3. 检查新配置中的模型列表恰为旧 8 种加 `coral`，没有删改历史方法、扩展选择、统计方案和评测指标。保留 UCI-HAR 在早期独立重跑中的 1.71 pp 波动以及阶段 C 负责人独立接收发现的最高 3.44 pp 跨 runner 波动。跨 runner 分数不可拼在同一张正式比较表。
4. 推送到现有 `codex/stage-b-method`，更新 PR #2 的增量交接证据并提交评论，等待负责人审核。不得自行合并、打 tag 或批准目标。
5. 阶段 C 接收方需要在单独的新工作树验证新 CORAL 接口和 9 方法配置，补签增量接收意见；**此前 8 方法的独立签收不自动覆盖新实现**。

### 五、最终汇报格式

请给出以下可核查信息：
- 新提交 SHA 和 PR #2 链接；
- CORAL 数学定义、对齐权重及其是否做了源验证选择；
- 修改/新增文件、旧方法保护清单；
- 两方向真实源域预实验指标、运行环境及结果/日志路径；
- G0/G1/G2/门禁测试和 CI 的实际结果；
- 新 9 方法冻结配置路径及文件 SHA256；
- 是否已满足**增量 G2 待负责人审核**条件、仍需阶段 C 接收什么；
- 未解决问题与明确的 `NOT RUN` 项。

请在本任务中独立连续完成能做的工作，优先保证算法正确性、数据隔离与结果可追溯。**本任务的终点是“CORAL 已实现并可提交 G2 增量验收”，不是进入正式目标域评测。**
