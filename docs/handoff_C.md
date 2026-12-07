# 阶段 C 交接记录（G3 待审核）

执行者：成员 B｜前置：G2 正式批准｜门禁：G3
状态：**正式双向、三种子、九方法评测已真实完成；主结果是严重负迁移，不是性能提升。**

## 1. 固定版本与运行

- `main` 批准记录：`1df3ca828ed201c3baddfcbdf8e1e613dab273cf`；PR #2 合并提交 `acb2eedb2de653cfbaa3c4abf179f864f187644f`。
- tag：`g2-method-v2-coral`（tag object `c4722f365472ba53dbc3e324b174e34c8221673a`），指向 `1df3ca8`。
- 批准配置：`configs/experiments/stage_b_final.v2.approved.json`，SHA256 `9e95c468cdecf7e0ee3ba80af5309fa8d5b4ab24ccdc6131355cbb430a526264`。
- 阶段 C **首轮正式运行**：GitHub Actions run [47784913469](https://github.com/DakerDack/sdmix-domain-generalization-course/actions/runs/47784913469)，head `e581eda97bb290f7b8e111dadfd97c1563233645`，全部 job success。本文件的正式表格/图表只使用该 run。
- 独立验证运行：[47788556177](https://github.com/DakerDack/sdmix-domain-generalization-course/actions/runs/47788556177) 全部 success；UCI→PAMAP2 九个方法目标指标与正式 run 逐值一致，PAMAP2→UCI 有 0–4.08 pp 跨 runner 波动，负结论不变。
- 另有一次 PR 触发的独立验证 [47790198985](https://github.com/DakerDack/sdmix-domain-generalization-course/actions/runs/47790198985)（head `8c9dd57`），仅作重复性检查，**不用于正式表格，也不覆盖首轮正式结果**。
- 失败/中止记录保留：47783506562（torch import 顺序）、47783669018（目标方向映射）、47786942306（已提交 manifest 冲突）。这些失败均未产生正式目标结果。
- 治理修复后，普通 PR CI 只跑静态/合成回归；真实目标评测只在 `workflow_dispatch` 且显式授权 `G3_TARGET_EVAL` 时执行。
- 环境：Python 3.13.7、torch 2.8.0+cpu、numpy 2.3.4、scipy 1.16.3、pandas 2.3.3、scikit-learn 1.7.2；每方向训练在同一 job 内完成（AMD EPYC 9V45），目标推理在 evaluate job（Intel Xeon 6975P-C）；均 CPU 2 线程。
- 训练：2 方向 × 9 方法 × 3 种子（7/17/27）× 20 epoch = **54 次 source-only 训练**。
- 目标推理：54 个 CNN checkpoint + RF 2 方向 × 3 种子 = 60 组目标结果。
- 全程未用目标数据做训练、归一化、超参、早停、方法或扩展选择。

## 2. 目标数据完整性与哈希

| 目标 | 受试者 | 窗口 | NPZ 字节 | NPZ SHA256 | 源 ZIP SHA256 |
|---|---:|---:|---:|---|---|
| UCI-HAR | 30 | 10,299 | 7,077,431 | `5e7b45756958c79e67623e7e48a25739b43f8e77c7aac9297efe0fc8e9694991` | `c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031` |
| PAMAP2 | 8 | 7,199 | 2,698,024 | `09bded9a1fc39e0faa4ca8cf14718617bc72c6b4075f4dc116f00571506886c9` | `76b3580bd5a804121f507717cb498c66a312ef5c774f4a78ac470e6558add352` |

- 清单：`artifacts/results/summary/target_manifest_uci_har.json`、`target_manifest_pamap2.json`。
- 每受试者/每类计数与 G1 冻结发布完全一致；`normalizer_fitted_on_target=false`。
- 导出脚本在写文件前强制 `FROZEN + G2_APPROVED`；本次是批准配置下的首次目标访问。

## 3. 主结果（三种子均值 ± 样本标准差；目标为最终测试）

### UCI-HAR → PAMAP2

| 方法 | 源验证 Macro-F1 | 目标 Macro-F1 | 目标 Balanced Acc. | 目标 Accuracy | 源→目标差 |
|---|---:|---:|---:|---:|---:|
| ERM | 91.95 | 8.69 ± 3.79 | 18.16 | 21.00 | -83.26 |
| Mixup | 92.47 | 12.42 ± 5.84 | 21.44 | 23.99 | -80.05 |
| Semantic Mixup | 91.54 | **22.46 ± 2.34** | 31.99 | 34.53 | -69.07 |
| Margin Mixup | 90.19 | 13.14 ± 6.47 | 21.98 | 24.36 | -77.05 |
| SDMix | 90.77 | 19.82 ± 1.49 | 31.68 | 33.93 | -70.95 |
| SDMix-A | 91.08 | 20.82 ± 5.33 | 30.75 | 32.44 | -70.26 |
| SDMix-B | 90.40 | 18.37 ± 1.93 | 26.41 | 27.51 | -72.03 |
| SDMix-A+B | 90.15 | 18.07 ± 5.76 | 26.03 | 26.94 | -72.08 |
| CORAL | 92.16 | 9.16 ± 3.19 | 18.72 | 21.51 | -83.00 |
| Random Forest | 84.88 | 7.80 ± 1.96 | 17.42 | 20.66 | -77.08 |

### PAMAP2 → UCI-HAR

| 方法 | 源验证 Macro-F1 | 目标 Macro-F1 | 目标 Balanced Acc. | 目标 Accuracy | 源→目标差 |
|---|---:|---:|---:|---:|---:|
| ERM | 76.48 | 2.23 ± 0.24 | 6.18 | 6.99 | -74.25 |
| Mixup | 77.87 | 2.58 ± 0.25 | 7.42 | 8.40 | -75.28 |
| Semantic Mixup | 77.57 | 2.29 ± 0.21 | 6.50 | 7.36 | -75.28 |
| Margin Mixup | 80.19 | 4.22 ± 3.48 | 8.74 | 9.36 | -75.97 |
| SDMix | 78.66 | **6.08 ± 6.13** | 12.61 | 13.02 | -72.59 |
| SDMix-A | 79.66 | 2.58 ± 0.36 | 6.75 | 7.62 | -77.08 |
| SDMix-B | 78.17 | 3.16 ± 1.36 | 7.07 | 7.91 | -75.01 |
| SDMix-A+B | 78.91 | 4.74 ± 3.88 | 9.76 | 10.12 | -74.18 |
| CORAL | 75.72 | 4.10 ± 3.48 | 7.13 | 7.73 | -71.62 |
| Random Forest | 71.50 | 6.44 ± 3.51 | 7.32 | 7.48 | -65.06 |

**训练源验证全部正常（75.7–92.5%），目标 Macro-F1 全部只有 2.2–22.5%；本轮没有运行随机基线，1/6 只是理想化参考，不能当作实际随机成绩。**

## 4. 负结果分析

1. **预测塌缩**：UCI→PAMAP2 几乎所有方法把绝大多数目标窗预测为 `lying`（ERM 98%、CORAL 96%、Mixup 91%）；PAMAP2→UCI 同样以 `lying` 为主（ERM 87%、Mixup 89%）。混淆矩阵显示 walking/sitting/standing 的召回几乎为 0。
2. **有数据支持的主要假设：轴向/位置差异**：源训练归一化统计显示 UCI 腰部手机重力主要在第 1 轴（mean `[7.892, 0.282, 0.848]`），PAMAP2 胸部 IMU 重力主要在第 2 轴（mean `[0.533, 7.937, 0.689]`）。两套设备局部轴近似旋转约 90°；G1 协议明确保留设备局部轴序，source-only 模型很可能无法把学到的姿态/重力方向迁移过去。**本阶段没有做因果隔离实验，不能排除活动执行、佩戴方式、采样/滤波、时序/标签等其他因素。**
3. **RF 也塌缩**：手写 36 维时/频特征的 RF 目标 Macro-F1 仅 7.80 / 6.44%，说明不是 CNN 特有的问题，而是输入分布/轴向层面的域偏移。
4. **CORAL 不能修复目标偏移**：本实现的 CORAL 只在源训练用户域之间对齐协方差，不使用目标数据；目标 Macro-F1 9.16 / 4.10%，与 ERM 接近，符合其设计边界。
5. **扩展未带来目标收益**：固定源验证选择为 UCI→PAMAP2 的 `SDMix-A+B`、PAMAP2→UCI 的 `SDMix-A`，但目标上：
   - UCI→PAMAP2：`SDMix-A+B − SDMix = -1.53 pp`，95% CI `[-3.95, +0.87]`（不显著）；
   - PAMAP2→UCI：`SDMix-A − SDMix = -3.44 pp`，95% CI `[-3.85, -3.05]`（负向）。
   - `SDMix − Mixup` 在 UCI→PAMAP2 为 `+6.46 pp`，CI `[+3.79, +8.84]`；但两者都远低于源验证和实用水平，不能解释为实用增益。

## 5. 统计与资源

- 三种子均值 ± 样本标准差（ddof=1）；受试者层面先对种子平均，再做 10,000 次配对 bootstrap，seed=20261204，95% percentile CI。
- **估计量区分**：主表是“全目标窗口 Macro-F1 → 三种子平均”；bootstrap 比较是“每个受试者内跨种子平均 Macro-F1 → 受试者等权平均 → 配对 bootstrap”。两者没有数学义务相等；CI **不是**主表总体差的置信区间，也不包含种子间方差。分别展示：

| 方向 | 比较（Macro-F1） | 主表总体差 (pp) | 等权受试者点估计 (pp) | 受试者 bootstrap 95% CI (pp) | n |
|---|---|---:|---:|---|---:|
| UCI→PAMAP2 | SDMix − Mixup | +7.398 | +6.463 | [+3.792, +8.841] | 8 |
| UCI→PAMAP2 | SDMix-A+B − SDMix | -1.750 | -1.531 | [-3.951, +0.873] | 8 |
| PAMAP2→UCI | SDMix-A − SDMix | -3.493 | -3.436 | [-3.846, -3.054] | 30 |

- “显著/不显著”只描述**固定三种子条件下、受试者等权平均**的差异；不能解读为主表总体指标的直接置信区间，也不能外推到新种子或新受试者。
- UCI 目标 30 位受试者、10,299 窗；PAMAP2 目标 8 位受试者、7,199 窗。PAMAP2 的 CI 明显更宽，不能把重叠窗当独立观测。
- 模型统一 26,118 参数；checkpoint 约 112 KB；每方向 27 次训练在同一 CPU job 内完成；批量推理约 2.4–2.7 μs/窗（CPU 2 线程，不含加载）。
- 训练耗时（三种子均值）：UCI 源约 4.4–12.3 s/方法，PAMAP2 源约 2.9–9.5 s/方法；这是课程小模型预算，不是在线部署延迟。

## 6. 图表与复现入口

- 图：`artifacts/figures/fig1_source_vs_target_macro_f1.{png,pdf}` 至 `fig9_resource_target_pareto.{png,pdf}`；`figure_manifest.json` 记录生成脚本 SHA、run id 与数据源。
- 统计/表格：`artifacts/results/summary/formal_summary.json`、`table_main.csv`、`table_per_class.csv`、`table_subjects.csv`、`table_resources.csv`、`table_predictions.csv`、`table_comparisons.csv`。
- 生成脚本：`analysis/collect.py`、`analysis/figures.py`、`analysis/statistics.py`、`analysis/integrity.py`、`analysis/export_target.py`、`analysis/evaluate_cnn_targets.py`、`analysis/evaluate_rf_targets.py`。
- **持久证据**：`artifacts/results/g3_v1/` 归档首轮正式 run 47784913469 的 60 个轻量目标结果 JSON、54 个源训练 result JSON、目标清单副本、`evidence.sha256` 和 `README.md`；不含原始 NPZ、模型权重或原始数据。验证 run 47788556177 / 47790198985 只作重复性检查，不覆盖该目录。
- CI workflow：`.github/workflows/stage-c-formal.yml`；普通 PR 只跑静态/合成回归，真实目标评测只在 `workflow_dispatch` 且 `authorization=G3_TARGET_EVAL` 时执行。重跑命令见 `analysis/README.md`。

## 7. G3 核对清单

| G3 要求 | 状态 | 证据 |
|---|---|---|
| 双向迁移按冻结配置完成 | 完成 | 54 次训练 + 60 组目标结果；run 47784913469 |
| 主基线/论文方法/扩展可追溯 | 完成 | 9 方法 + RF；每结果含 config/checkpoint/target 哈希 |
| 三个随机种子、RF CV 方差 | 完成 | 7/17/27；RF 源域 Stage A CV 方差沿用 |
| 原方法组件消融、扩展消融 | 完成 | ERM/Mixup/Semantic/Margin/SDMix；A/B/AB/CORAL；见 fig8 |
| 类别/用户/域级误差、混淆矩阵、资源 | 完成 | fig4–fig7、table_per_class/subjects/resources |
| 图表可从原始记录再生成 | 完成 | `analysis/figures.py` + `figure_manifest.json` |
| 目标评价无重调参反馈环 | 完成 | 目标仅最终评测；未做目标选择/调参 |
| `handoff_C` 含版本、目录、局限 | 完成 | 本文 |

## 8. 失败项与限制（必须保留）

- **主结果是负迁移**：目标 Macro-F1 2.2–22.5%，不能声称 SDMix 或扩展在跨数据集上有效；源验证高分不能外推。
- **域偏移主要假设（未做因果确证）**：腰部手机与胸部 IMU 的轴向/位置差异；G1 协议保留设备局部轴，未做目标对齐。未排除活动执行、佩戴、采样等其他因素。
- **鲁棒性扰动实验 NOT RUN**：主结果已出现目标塌缩，且扰动协议未在目标打开前冻结到配置中；按项目规则标记 NOT RUN，未用于选择或调参。
- **完整论文准确率 NOT RUN**；**GPU 一致性 NOT RUN**；DSADS 仅有限步重建核验，不能报告完整准确率。
- PAMAP2 目标仅 8 位受试者，受试者级 CI 宽；不能把重叠窗或种子当独立受试者。
- 跨 runner 数值波动仍存在；正式表格只使用 run 47784913469 的同 run 结果，不跨 run 拼接。
- 目标 NPZ 由 CI 独立进程导出；未把目标标签回流训练、超参或方法选择。

## 9. 结论

在冻结的 source-only 协议下，UCI-HAR ↔ PAMAP2 的跨数据集迁移**失败**：源域性能正常，但目标域预测塌缩到 `lying`，所有方法数值很低。该结果不是调参失败；传感器位置/轴向差异是有数据支持的主要假设，但本阶段未做因果隔离实验，不能排除活动执行、佩戴、采样等其他因素。CORAL（仅源域对齐）和团队扩展均未能弥补。后续工作若要改善，应在**打开目标前**预注册目标无关的轴向/位置对齐或目标自适应方案，并重新冻结协议，而不是在当前结果上回选。
