# Codex 执行任务：Performance V3 — 兼顾方向鲁棒性和静态姿态可辨识性

**任务状态：V3 NEW PROTOCOL / DEVELOPMENT ONLY。必须先独立预注册，再执行开发训练；USC-HAD HOLDOUT_NOT_OPENED，任何正式独立目标评测均未授权。**

仓库：`DakerDack/sdmix-domain-generalization-course`；工作分支：`research/performance-v3`，从 V2 失败封存提交 `09b9ecd0aee556c4f4b47756ac20bdbadaf59d7c` 新切出，新增 PR 以 `research/performance-v2` 为 base。**不得在 V2 分支直接修改原文档、选择规则或训练结果，不得推送 main**。V3 建立新的 `src/performance_v3/`、`configs/performance_v3/`、`docs/performance_v3/`、`tests/performance_v3/`、`artifacts/performance_v3/dev/`；继承但只读使用 V2 的源数据与物理特征算子，禁止改动 G1/G2/G3/V2 冻结成果。先读 `AGENTS.md`、`docs/01_assignment_requirements.md`、`docs/05_quality_gates.md`、`docs/performance_v2/{audit,results,preregistered_protocol}.md`、`src/performance_v2/{data,physics,train,summarize}.py`、`artifacts/performance_v2/dev/summary_v1/summary.json`。

## A. 确定问题，不再盲目加超参

V2 同一五类**探索性跨库开发**证据（不是新独立测试）：
- B0-SDMix，UCI→PAM `20.45±3.32%`；PAM→UCI `6.63±0.75%`。
- R2-SDMix，`46.50±9.07%`、`52.08±7.00%`；R2-ERM `47.53±3.13%`、`52.22±2.87%`。
- R3（全 SO(3) 旋转增强）`44.90±5.37%`、`45.59±4.03%`。
- R2 UCI→PAM 的 standing 召回仅 `0.092%`；R3 PAM→UCI 的 sitting 召回仅 `1.901%`；两者 pooled 源验证相对基线退化超过 V2 预注册 5pp 门槛。**V2 正式 DEVELOPMENT_FAILED，不允许事后放宽 V2 阈值或重新选择**。
- 强信号：表征变化比 SDMix 损失本身更重要；纯旋转不变特征易丢失区分部分静态姿态的方向信息，但“设备坐标差异是 V1 全部失败根因”未被证明。

**V3 核心假设 H-V3**：保留 R2 的方向鲁棒运动特征，同时加入受正则化/受限的姿态信息分支，并且避免粗暴全 SO(3) 旋转增强，可在跨设备开发中显著减少 sitting/standing 类别塌缩，同时维持 Macro-F1、源域验证和种子稳定性。

注意：单点腰/胸加速度未必能从严格旋转不变信号中可靠区分静止坐/站；若数据本身信息不足，应记录不可辨识上限，不能编造特征或通过目标标签补齐。

## B. P0：新协议预注册，必须先完成且先提交

在**编写 V3 模型及查看新 V3 实验结果之前**，先创建完整 `docs/performance_v3/preregistration.md` 与 `configs/performance_v3/development.v1.json`，单独首个 commit，记其 SHA。包含：
- 五类 `walking/upstairs/downstairs/sitting/standing`；UCI/PAM 原定义、25Hz/64点/单位/排除与 V2 完全一致；`USC-HAD` 仅是新一次性目标候选，`HOLDOUT_NOT_OPENED`。
- V3 仅利用**已见** UCI/PAM 数据做开发，train/validation 保持独立用户组；单源 `uci_only` / `pam_only` 与 `pooled` 三模式不变。跨库开发是探索，不是独立结论。
- 事前固定种子 `7,17,27`、训练 `20 epochs`、batch128、Adam lr=.001 wd=.0005、固定最早最佳源验证 Macro-F1 checkpoint、设备 CPU2线程（若受限必须记录实际环境）、同一输入采样与公平数据预算。
- 至多 **8 个预先列出的方法/消融**、三模式、三随机种子（最多 72 次完整源训练，不含固定最多8次一轮 smoke）。可以直接复用完全相同模型和训练条件下的 V2 B0/R2 源开发已冻结基线结果，但必须记录复用证据/版本；模型容量不同时需有容量匹配对照，不能将更大的编码器与原始小模型强行归因比较。
- 事前固定物理特征、模型分支输入、融合方式、正则化权重和**最多一个**物理有依据的有限旋转增强配置；不允许看新开发结果后无限搜索，也不允许通过改变类定义、删掉坐/站提升分数。
- 书面声明假设、控制变量、开发选择规则、停止条件与异常处理，不能使用 V1/V2 已见目标结果当作独立性能宣称。

**强制候选科学设计（先按可实施性审计，再冻结最终完整清单）**：
1. B0 源三轴 ERM/SDMix，已运行的基线。
2. R2 方向鲁棒特征 + ERM/SDMix，已运行的基线，**作为最重要的较强参照**。
3. V3 hybrid：方向鲁棒运动分支 + 弱方向依赖的局部姿态/重力分支，具明确门控或残差融合；`hybrid-ERM` 和 `hybrid-SDMix` 两个同容量对照。
4. 一项事前固定的**有限物理旋转增强**（推荐围绕单窗估计的重力轴随机转动，保留重力主方向；或仅有限幅度小倾斜），在 hybrid 上比较有/无增强，不要重复全 SO(3) 盲目随机化；确保训练/推理物理含义一致，不能把它包装成已经标定的全球竖直方向。
5. 必须有**融合消融**（例如去姿态支路或去不变支路），若超过8个方法则以独立合成特征消融替代额外完整训练；模型容量/参数量、训练开销、source-only 统计与实现消融需说明。
6. 只允许在已见两库的**开发数据**上改进或选择；新目标 USC 无论原始信号、标签分布、特征统计还是模型分数，任何信息都不准提前读取。

**建议 V3 预注册合格条件（在首个开发训练前原样冻结，可以更严格但不能事后宽松）**：
- 两方向跨库开发 Macro-F1 的平均值相较固定 **R2-ERM** 至少 `+2 个百分点`，每个方向不劣于 R2-ERM `2pp` 以上；
- 两方向每个类别的三种子平均 recall 均至少 `20%`（可把更高的 40% 作为目标，不可通过删除难类达到）；
- `pooled` 中每个源域受试者留出验证 Macro-F1 相较 V2 B0-SDMix 均不下降超过 `5pp`；
- 每方向三个种子中至少两个达到相对 R2-ERM 不差于 `2pp`；公平记录种子方差；
- 所有候选还要在静态 sitting/standing 和动态 walking/stairs 的 per-class F1、confusion、rotated pressure、资源预算上分别说明优劣。目标 Macro-F1 ≥70% 是课程内部挑战目标，不是通关门槛。
- 任一条件失败为 `DEVELOPMENT_FAILED`、不挑种子、不放松规则、不解封 USC；所有失败档案保留。失败若可能来自设计物理不可辨识性，提交假设与证据而非扩增无穷方法。

## C. P1：按已登记协议实现、调试、真实开发验证

1. 先写合成测试：刚体旋转特性（含近零重力）、姿态信息保留与退化例子、训练与评估视图一致、训练归一化只拟合 source、用户组独立、五分类、no-target-I/O 门禁、预算/seed/候选白名单、数值稳定性。测试覆盖率不低于 80%。
2. 实现 V3 dual branch，明确输入 [N,3,64] 到物理运动/姿态分量，配置中记录各分支通道、宽度、融合权重。对照模型必须隔离“物理表示提升”与“SDMix loss 提升”；若一个 3-axis IMU 从物理上无法区分静态姿态，不应写成实现错误。
3. 先最小一轮 smoke，再同一干净科学提交下完成至多72次三种子、三模式全矩阵训练，20 epoch，统一运行环境。记录每轮、每模型的每类召回、F1、混淆矩阵、各目标受试者、样本量、源域验证、固定旋转压力、参数/时间/推理延迟。
4. 用专门的 `src/performance_v3/summarize.py` 严格按 P0 冻结规则自动决定是否满足所有门禁，生成 `docs/performance_v3/results.md`、`artifacts/performance_v3/dev/` 不可覆盖的逐次记录、摘要、SHA256 清单、日志、依赖与 Git SHA。
5. 保留旧 V1 六类及 V2 五类原结果，不用五类分数和六类分数直接相减。所有定量增益仅在**同一五类开发协议**上比较。

## D. P2：停止于审核，不做独立目标评测

只有开发条件全部满足，才可生成 `configs/performance_v3/final.candidate.json` 和 `docs/performance_v3/holdout_protocol.md` 的**待审核草案**，为 USC 说明五类静态语义、许可要求、全部目标试次/受试者完整性核对、一次性统一评测、选定全部模型/三种子、独立数据保管/许可证据与 owner approval。无论结果好坏，状态最少保持 `P2_REVIEW_PENDING`，不得写 `G3_5_APPROVED`，未授权前不得打开 USC-HAD 数据。

V3 不创建、刷新、覆盖真实目标域文件；不得借 V1/G3 目标日志对本轮 source-only 训练重新调参；CI PR 只跑合成/静态测试，不自动下载目标或在 PR 时训练完整矩阵。

## E. 工程行为及汇报

- 先交首份 V3 预注册 commit，后写代码及训练；全程在 `research/performance-v3`，不要改 `research/performance-v2`、`main`。
- 遇到一般环境报错自行排查，真实阻塞保留失败原因；有能力连续推进到 P2 则连续完成。
- 各阶段真实输出、完成数量、PASS/FAIL、不可比性、保管隔离与新结果来源清楚标注。无训练则标 `NOT RUN`，失败不能省略；不得改 G1/G2/G3/V2 正式结果。
- 个人报告、团队 PPT 暂缓；本轮专注性能与类别可靠性。
- 审核入口为新 V3 PR（base=`research/performance-v2`），只有经负责人独立验收才允许合并 V3；V2 原失败合同不得改写。
