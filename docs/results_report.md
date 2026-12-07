# 阶段 C 正式结果报告：UCI-HAR ↔ PAMAP2 跨数据集迁移

**一句话结论**：在冻结的 source-only 协议下，九种深度方法和 Random Forest 的源域验证 Macro-F1 为 75.7–92.5%，但跨数据集目标 Macro-F1 仅 2.2–22.5%，预测塌缩到 `lying`；有数据支持的主要假设是腰部手机与胸部 IMU 之间的轴向/位置差异，但本阶段未做因果隔离，不能排除活动执行、佩戴、采样等其他因素。这是**严重负迁移**，不是可宣称的性能提升。

- 正式运行：[run 47784913469](https://github.com/DakerDack/sdmix-domain-generalization-course/actions/runs/47784913469)
- 批准配置：`stage_b_final.v2.approved.json`，SHA256 `9e95c468...`
- 目标数据：UCI-HAR 30 人/10,299 窗；PAMAP2 8 人/7,199 窗
- 种子：7 / 17 / 27；预算：20 epoch；设备：CPU 2 线程
- 未使用目标标签做训练、归一化、超参、早停或方法选择

## 1. 研究问题

RQ1：在统一三轴加速度、相同骨干和训练预算下，SDMix 相对 ERM / Mixup 能否改善未见目标数据集的 Macro-F1 和 Balanced Accuracy？

RQ2：稳健语义半径（A）、域均衡配对（B）、A+B 以及 source-only CORAL 能否改善跨数据集结果？

RQ3：这些差异在两个迁移方向、不同用户和类别上是否稳定？在什么条件下失效？

## 2. 数据与协议

- **源域**：UCI-HAR 或 PAMAP2 的源训练用户；模型选择只用源验证用户。
- **目标域**：另一数据集全部合法窗口，仅在最终评测时打开。
- **预处理**：25 Hz、64 点（2.56 s）；UCI `total_acc` 三轴 × 9.80665 转 m/s²；PAMAP2 胸部 ±16g 三轴；保留设备局部轴序和重力分量；抗混叠 `resample_poly`。
- **标签**：六类统一映射（walking / upstairs / downstairs / sitting / standing / lying）。
- **防泄漏**：用户/记录分组；训练统计量只来自源训练用户；目标 NPZ 不拟合归一化。
- **完整性**：UCI 30 人/10,299 窗（SHA `5e7b...`）；PAMAP2 8 人/7,199 窗（SHA `09bd...`）；源 ZIP 指纹与 G1 一致。

## 3. 方法

- 统一骨干：两层 Conv1d（3→16→32，kernel 9）+ BN/ReLU + 2× 池化 + 64 维瓶颈 + 六类线性分类器，26,118 参数。
- 方法矩阵（9）：ERM、Mixup、Semantic Mixup、Margin Mixup、SDMix、SDMix-A、SDMix-B、SDMix-A+B、CORAL；另有 Stage A 冻结的 Random Forest。
- 训练：Adam，lr=0.001，wd=0.0005，batch=128，20 epoch，CPU 2 线程；每轮源验证 Macro-F1 选最佳 checkpoint，平局取最早轮。
- CORAL：源训练用户域之间的无偏协方差对齐，固定 λ=1.0，不使用目标数据。
- 扩展选择：首轮源验证预先选择 UCI→PAMAP2 为 `SDMix-A+B`、PAMAP2→UCI 为 `SDMix-A`；正式评测保留全部九方法，不因目标结果重选。

## 4. 主结果

### 4.1 双向目标 Macro-F1

![Source vs target](../artifacts/figures/fig1_source_vs_target_macro_f1.png)

*Fig. 1：源验证与目标测试 Macro-F1。源域 75.7–92.5%，目标域 2.2–22.5%；红色为目标。本轮没有运行随机基线，图中不画 1/6 参考线，避免把理想化数值当作实际随机成绩。*

| 方法 | UCI→PAMAP2 源 | UCI→PAMAP2 目标 | PAMAP2→UCI 源 | PAMAP2→UCI 目标 |
|---|---:|---:|---:|---:|
| ERM | 91.95 | 8.69 ± 3.79 | 76.48 | 2.23 ± 0.24 |
| Mixup | 92.47 | 12.42 ± 5.84 | 77.87 | 2.58 ± 0.25 |
| Semantic Mixup | 91.54 | **22.46 ± 2.34** | 77.57 | 2.29 ± 0.21 |
| Margin Mixup | 90.19 | 13.14 ± 6.47 | 80.19 | 4.22 ± 3.48 |
| SDMix | 90.77 | 19.82 ± 1.49 | 78.66 | **6.08 ± 6.13** |
| SDMix-A | 91.08 | 20.82 ± 5.33 | 79.66 | 2.58 ± 0.36 |
| SDMix-B | 90.40 | 18.37 ± 1.93 | 78.17 | 3.16 ± 1.36 |
| SDMix-A+B | 90.15 | 18.07 ± 5.76 | 78.91 | 4.74 ± 3.88 |
| CORAL | 92.16 | 9.16 ± 3.19 | 75.72 | 4.10 ± 3.48 |
| Random Forest | 84.88 | 7.80 ± 1.96 | 71.50 | 6.44 ± 3.51 |

*均值 ± 样本标准差（3 个种子）；目标为最终测试，不是源验证。*

### 4.2 Balanced Accuracy 与 Accuracy

![Balanced accuracy](../artifacts/figures/fig3_target_balanced_accuracy.png)

*Fig. 3：目标 Balanced Accuracy；所有方法数值都很低。本轮没有运行随机基线，1/6 不应被当作实际随机成绩。*

完整 Accuracy、每类 P/R/F1、每受试者结果见 `artifacts/results/summary/table_main.csv`、`table_per_class.csv`、`table_subjects.csv`。

## 5. 负结果分析

### 5.1 预测塌缩

![Predicted distribution](../artifacts/figures/fig4_predicted_class_distribution.png)

*Fig. 4：目标预测类别分布。UCI→PAMAP2 的 ERM 把 98% 的窗口预测为 `lying`，CORAL 为 96%；PAMAP2→UCI 的 ERM/Mixup 也以 `lying` 为主。*

![Confusion matrices](../artifacts/figures/fig5_target_confusion_matrices.png)

*Fig. 5：代表性方法的行归一化混淆矩阵。walking/sitting/standing 的召回几乎为 0，错误集中到 `lying`。*

### 5.2 有数据支持的主要假设：传感器位置/轴向差异

源训练归一化统计：

- UCI-HAR（腰部手机）：mean `[7.892, 0.282, 0.848]`，scale `[4.056, 3.831, 3.505]`；重力主要在第 1 轴。
- PAMAP2（胸部 IMU）：mean `[0.533, 7.937, 0.689]`，scale `[1.390, 4.018, 4.723]`；重力主要在第 2 轴。

两套设备的局部轴近似相差约 90°。G1 协议明确“保留设备局部轴序和重力分量”，没有做人体坐标对齐；一个可能机制是 source-only 模型学到的重力方向/姿态特征无法迁移，目标输入落到了训练分布之外。**本阶段没有做因果隔离实验**，不能排除活动执行、佩戴方式、采样/滤波、时序/标签等因素；“换随机种子或调参不能解决”只是基于当前固定协议和负结果的判断，不是因果证明。

### 5.3 Random Forest 与 CORAL

- RF 的 36 维时/频特征同样依赖轴向和重力方向；目标 Macro-F1 仅 7.80 / 6.44%，与 CNN 的塌缩一致，说明问题在输入分布而非某个网络结构。
- CORAL 只在**源训练用户域之间**对齐协方差，不使用目标数据；目标 9.16 / 4.10%，与 ERM 接近，符合其设计边界。它不是目标域自适应方法。

### 5.4 扩展比较：两种估计量

**主表总体差** = 全目标窗口 Macro-F1 的三种子平均之差；**等权受试者点估计** = 每个受试者内跨种子平均 Macro-F1 后，对受试者等权平均的差。受试者 bootstrap（10,000 次，seed 20261204，95% percentile CI）只描述后者；**它不是主表总体差的置信区间，也不包含种子间方差**。

| 方向 | 比较（Macro-F1） | 主表总体差 (pp) | 等权受试者点估计 (pp) | 受试者 bootstrap 95% CI (pp) | n |
|---|---|---:|---:|---|---:|
| UCI→PAMAP2 | SDMix − Mixup | +7.398 | +6.463 | [+3.792, +8.841] | 8 |
| UCI→PAMAP2 | SDMix-A+B − SDMix | -1.750 | -1.531 | [-3.951, +0.873] | 8 |
| PAMAP2→UCI | SDMix-A − SDMix | -3.493 | -3.436 | [-3.846, -3.054] | 30 |

- `SDMix − Mixup` 在 UCI→PAMAP2 上两种估计都为正，但两者都远低于源验证和实用水平，不能解释为实用增益。
- UCI→PAMAP2 的 `SDMix-A+B − SDMix` CI 包含 0；在这个固定三种子、受试者等权估计量下没有稳定差异。
- PAMAP2→UCI 的 `SDMix-A − SDMix` 在该估计量下 CI 低于 0；这只描述固定种子下受试者等权的差异，不能外推到新种子/新受试者，也不能当作主表总体指标的置信区间。
- 目标是描述性最终评测；没有根据这些结果回头改方法、调参或重选扩展。

## 6. 消融与资源

![Ablation](../artifacts/figures/fig8_target_ablation.png)

*Fig. 8：原论文组件（ERM/Mixup/Semantic/Margin/SDMix）与团队扩展（SDMix/A/B/A+B/CORAL）的目标 Macro-F1；所有柱数值都很低。*

![Resources](../artifacts/figures/fig9_resource_target_pareto.png)

*Fig. 9：目标 Macro-F1 与训练时间 / 批量推理延迟；模型规模相同，资源差异主要来自 Mixup 配对/半径更新。*

- 参数量统一 26,118；checkpoint 约 112 KB。
- 训练耗时（三种子均值）：UCI 源约 4.4–12.3 s/方法；PAMAP2 源约 2.9–9.5 s/方法。
- 批量推理约 2.4–2.7 μs/窗（CPU 2 线程，不含加载）。
- 训练和评估均为 CPU；GPU 一致性 NOT RUN。

## 7. 讨论与失效条件

**为什么失败**：跨数据集 DG 的常见假设是输入空间存在可迁移的语义特征。本实验的两个数据集不仅活动执行不同，而且传感器位置（腰部 vs 胸部）和局部坐标系不同；在禁止目标对齐的 source-only 协议下，模型把目标输入映射到了错误的姿态语义，预测塌缩到 `lying`。

**什么情况下可能改善**（只能作为后续工作，不能在本次结果上回选）：
1. 在打开目标前预注册**目标无关**的轴向/位置对齐（例如固定的人体坐标变换、重力方向归一化），并重新冻结协议；
2. 使用允许目标无标签数据的域自适应（如目标 CORAL/DANN），但这会改变题目“域泛化”设定；
3. 选择传感器位置更接近的数据集，或增加源域位置多样性。

**不能声称**：SDMix 或团队扩展在 UCI-HAR↔PAMAP2 上取得目标域提升；源验证高分不能外推到目标域；本结果不能用于选择扩展。

## 8. 可复现性与限制

- 所有数值来自 **首轮正式 run 47784913469** 的真实 JSON；图表由 `analysis/figures.py` 从 `formal_summary.json` 生成，没有手工编辑数值。
- 目标 NPZ 清单、SHA256、用户/窗口/类别计数在 `artifacts/results/summary/target_manifest_*.json`。
- **持久证据**：`artifacts/results/g3_v1/` 归档首轮正式 run 的 60 个目标结果 JSON、54 个源训练 result JSON、目标清单副本、`evidence.sha256` 和 `README.md`；不含原始 NPZ、模型权重或原始数据。验证 run 47788556177 / 47790198985 仅作重复性检查，不覆盖正式结果。
- 54 次训练、60 组目标结果、三种子、受试者等权 bootstrap 均可从 `analysis/README.md` 的命令重跑；普通 PR CI 只跑静态/合成回归，真实目标评测需手动授权。
- 限制：PAMAP2 目标仅 8 位受试者，CI 宽；重叠窗不是独立观测；跨 runner 数值波动存在；鲁棒性扰动、GPU 一致性、完整论文准确率 NOT RUN。
- 负结果和失败记录保留；没有把 NOT RUN 写成 PASS。

## 9. 结论

本阶段完成了课程要求的双向、九方法、三种子、正式目标评测、消融、类别/用户/混淆矩阵和资源分析。核心发现是一个**诚实的负结果**：在保留设备局部轴序的 source-only 协议下，UCI-HAR 与 PAMAP2 之间的传感器位置/轴向差异造成严重负迁移，所有方法目标 Macro-F1 仅 2.2–22.5%。这为后续“目标无关对齐/目标自适应”研究提供了明确的失效条件，也说明不能把源域验证成绩当作跨数据集性能。
