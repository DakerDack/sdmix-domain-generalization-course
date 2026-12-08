# S1：作者与两库六类真实结果

固定科学提交`3c0e48e6ba53de2b4b314a27a60d14e31eef746c`。A完成36/36次150轮/8551步、3个3步smoke，B完成147/147次20轮、7个单轮smoke。完整失败、历史、checkpoint SHA及每类/每人结果归档；原始数据和权重仅在忽略目录。

## A：DSADS cross_people（Accuracy%，四任务等权）

| 方法 | env0 | env1 | env2 | env3 | 四任务平均 ± 种子SD |
|---|---:|---:|---:|---:|---:|
| erm | 87.46 ± 1.79 | 77.12 ± 2.74 | 86.23 ± 2.48 | 81.70 ± 1.10 | 83.12 ± 0.50 |
| mixup | 89.30 ± 4.00 | 79.04 ± 1.60 | 86.40 ± 2.02 | 83.83 ± 1.93 | 84.64 ± 0.92 |
| sdmix | 91.29 ± 0.67 | 80.75 ± 1.25 | 87.19 ± 1.60 | 82.31 ± 3.43 | 85.38 ± 1.21 |

SDMix−ERM Accuracy +2.259pp，SDMix−Mixup +0.742pp。受试者等权Macro-F1增益及描述性CI另在[A汇总](../../artifacts/performance_recovery/A_summary_v2.json)，不能将Accuracy差与F1 CI混为一个估计量。

[作者运行48026207971](https://github.com/DakerDack/sdmix-domain-generalization-course/actions/runs/48026207971)全部成功，四个下载artifact服务器digest已验证，39个checkpoint文件SHA与逐run一致。全部源验证最早最优checkpoint核实。MIT官方SDMix代码迁移到CPU，ERM/Mixup对照单独标明。仅一个Linux/CPU科学环境完整运行，Windows作者全矩阵NOT RUN、GPU NOT RUN，不能声称多环境位级复现。

数据来自UCI原始DSADS，NPY重建与原作者NPY归一化/切窗步幅/行顺序一致性UNKNOWN（原链接再核实HTTP409）；因此是完整训练的paper-aligned重建基准，**不是已复现论文数值**。官网与arXiv v1结果表本身数值有差异；本轮85.38%低于两种外部报告，不选择性称成功。作者源验证80/20窗级切分保留用于协议对照，不能叫严格跨受试者内验证。

## B：严格六类分组跨人（受试者等权Macro-F1%，先跨种子平均）

| 方法 | UCI 30人（±种子SD） | PAM 8人（±种子SD） |
|---|---:|---:|
| erm | 91.24 ± 0.59 | 64.10 ± 2.24 |
| mixup | 91.49 ± 0.65 | 65.97 ± 0.15 |
| semantic_mixup | 91.25 ± 0.70 | 66.34 ± 1.11 |
| margin_mixup | 88.16 ± 0.81 | 62.76 ± 2.37 |
| sdmix | 87.17 ± 0.98 | 63.07 ± 0.77 |
| sdmix_ab | 87.12 ± 1.73 | 63.93 ± 3.24 |
| coral | 91.57 ± 0.50 | 65.57 ± 1.57 |

UCI三外折、PAM四外折，每人全部记录/窗口先分组；内验证受试者选checkpoint，外折仅在模型冻结后评估。所有六类保留，未改G1输入与滤波。当前人群已被历史研究见过，属于探索性组外评估，不是新独立目标。

## 预声明比较与门禁

| 数据 | 比较 | 主估计增益pp | 描述性95%CI pp | 全门禁 |
|---|---|---:|---|---|
| uci_har | mixup-erm | +0.248 | [-0.663, +1.107] | FAIL |
| uci_har | sdmix-erm | -4.072 | [-6.274, -1.945] | FAIL |
| uci_har | sdmix-mixup | -4.320 | [-6.683, -2.019] | FAIL |
| uci_har | sdmix_ab-sdmix | -0.049 | [-1.337, +1.381] | FAIL |
| uci_har | coral-erm | +0.326 | [-0.267, +0.918] | FAIL |
| pamap2 | mixup-erm | +1.878 | [-1.456, +5.303] | FAIL |
| pamap2 | sdmix-erm | -1.030 | [-4.609, +3.233] | FAIL |
| pamap2 | sdmix-mixup | -2.909 | [-6.207, +0.241] | FAIL |
| pamap2 | sdmix_ab-sdmix | +0.868 | [-1.978, +4.073] | FAIL |
| pamap2 | coral-erm | +1.477 | [+0.136, +3.356] | FAIL |

B没有比较通过全部预注册门禁；PAM CORAL的描述性CI虽高于零，增益1.477pp仍未到2pp，不能调低门槛。UCI SDMix相对ERM −4.072pp；PAM −1.030pp。本轮证据不支持SDMix总是优于ERM，也不支持A+B普遍有效。

CI：每人先跨固定三种子平均，10000次配对受试者bootstrap（seed20261208）；条件于已拟合折模型，不包含新种子和训练抽样不确定性，外折之间训练集重叠未在此bootstrap建模。所有多重探索比较公开，未校正CI不称确认性显著。窗口池化OOF、BA/Accuracy、每类召回/F1、每人分数、方差和成本另见[B汇总](../../artifacts/performance_recovery/B_summary.json)。

## 后续依据与边界

PAM不同外折/受试者表现分散；胸部坐站方向接近，腕/踝具有不同真实动态与缺失机制。仅凭这些数据不能确证位置是唯一根因；足以支持一个有界、可证伪的位置源采样/选择研究。下一步独立冻结S2配置：不改CNN，不扩超参，仅比较均衡源位置采样与最差源位置验证选择。两库跨人结果绝不替代原G3跨库失败。

USC-HAD **HOLDOUT_NOT_OPENED**，G4暂停，报告/PPT NOT RUN。当前未证明可靠独立跨设备提升，不建议凭S1解封。
