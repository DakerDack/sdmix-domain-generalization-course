# S2：真实位置源研究结果与门禁

**144/144训练完成；所有预注册候选资格FAIL；USC-HAD HOLDOUT_NOT_OPENED。** 完成研究矩阵不表示性能突破或G4获批。

合同提交`68070a2275a574f793550b1da02bfd20494cc3f3`先于实现；科学提交`151fbee583d2b03204c910779ffcaf4238032797`。配置SHA256 `899ea3e2bab59d68df194220512d933a323d82f0787383e4d2c36680f967b802`。4个单轮smoke独立保留，不选型；正式144次均20虚拟轮、3固定种子，同CNN26118参数，训练总墙钟1194.02秒（约19.90分钟）。

## 六类跨受试者且跨位置（受试者等权Macro-F1，%）

先对每个人×位置跨种子平均，再对三位置平均，最后八人等权；每位置列也为八人等权。±为主估计量三个种子之间的样本SD。不是窗口池化分数，不与G3/V2/V3协议作直接增益相减。

| 训练/选择 | 腕留出 | 胸留出 | 踝留出 | 三位置平均 ± 种子SD |
|---|---:|---:|---:|---:|
| erm/pooled | 11.62 | 14.60 | 25.99 | 17.40 ± 0.51 |
| erm/worst_source_location | 11.26 | 16.78 | 27.18 | 18.41 ± 0.97 |
| sdmix/pooled | 11.20 | 15.49 | 24.67 | 17.12 ± 1.97 |
| sdmix/worst_source_location | 9.88 | 19.19 | 26.31 | 18.46 ± 2.28 |
| balanced_erm/pooled | 12.19 | 14.27 | 25.55 | 17.34 ± 1.23 |
| balanced_erm/worst_source_location | 9.60 | 15.12 | 28.21 | 17.65 ± 1.35 |
| balanced_sdmix/pooled | 11.18 | 15.40 | 26.08 | 17.55 ± 1.70 |
| balanced_sdmix/worst_source_location | 11.05 | 18.17 | 26.66 | 18.63 ± 1.74 |

## 预注册增益与全部门禁

| 相对固定对照 | 平均增益pp | 描述性95%CI pp | ≥2pp | 每位置不劣2pp | 各位置六类召回≥20% | ≥2/3种子正增益 | 全门禁 |
|---|---:|---|---|---|---|---|---|
| balanced_erm/pooled - erm/pooled | -0.066 | [-1.107, +1.174] | FAIL | PASS | FAIL | PASS | FAIL |
| balanced_sdmix/pooled - sdmix/pooled | +0.431 | [-0.786, +1.539] | FAIL | PASS | FAIL | FAIL | FAIL |
| erm/worst_source_location - erm/pooled | +1.006 | [+0.283, +1.881] | FAIL | PASS | FAIL | PASS | FAIL |
| sdmix/worst_source_location - sdmix/pooled | +1.341 | [+0.348, +2.251] | FAIL | PASS | FAIL | PASS | FAIL |
| balanced_erm/worst_source_location - erm/pooled | +0.243 | [-0.851, +1.499] | FAIL | FAIL | FAIL | FAIL | FAIL |
| balanced_sdmix/worst_source_location - sdmix/pooled | +1.509 | [-0.016, +2.734] | FAIL | PASS | FAIL | PASS | FAIL |

最差源位置验证选择相对池化选择在ERM/SDMix分别有+1.006/+1.341pp改善，其描述性CI高于零；但提升不足2pp且类别门禁失败。均衡采样单独对ERM −0.066pp、对SDMix +0.431pp，不支持其带来稳定实质改善。联合策略也未通过门槛，不能只挑一个踝部或一个种子声称突破。

## 必须保留的逐类失败

| 方法/目标位置 | walking召回 | upstairs | downstairs | sitting | standing | lying |
|---|---:|---:|---:|---:|---:|---:|
| erm/pooled/wrist | 0.00 | 0.69 | 47.14 | 6.12 | 0.74 | 65.27 |
| erm/pooled/chest | 6.90 | 37.72 | 10.63 | 0.48 | 0.00 | 97.46 |
| erm/pooled/ankle | 32.94 | 1.56 | 67.57 | 49.42 | 43.46 | 12.91 |
| sdmix/pooled/wrist | 1.85 | 2.14 | 19.65 | 5.81 | 0.71 | 75.09 |
| sdmix/pooled/chest | 0.00 | 25.36 | 32.80 | 4.54 | 0.00 | 93.06 |
| sdmix/pooled/ankle | 3.30 | 1.95 | 85.02 | 41.20 | 47.52 | 27.30 |
| sdmix/worst_source_location/wrist | 0.70 | 0.84 | 12.15 | 6.43 | 0.74 | 81.51 |
| sdmix/worst_source_location/chest | 0.20 | 45.76 | 28.25 | 14.05 | 0.00 | 96.92 |
| sdmix/worst_source_location/ankle | 4.54 | 1.53 | 81.91 | 36.70 | 52.65 | 36.08 |
| balanced_sdmix/worst_source_location/wrist | 0.44 | 0.98 | 16.73 | 8.94 | 0.72 | 79.28 |
| balanced_sdmix/worst_source_location/chest | 0.00 | 50.48 | 27.69 | 21.32 | 0.00 | 81.11 |
| balanced_sdmix/worst_source_location/ankle | 4.87 | 1.23 | 85.48 | 35.48 | 66.65 | 25.08 |

完整每类F1、召回、precision、support、混淆矩阵、每人分数、所有轮次源验证、模型指纹均在[逐run证据](../../artifacts/performance_recovery/S2_formal_v1/)及[机器汇总](../../artifacts/performance_recovery/S2_summary.json)。未做随机基线实测，不把1/6当实测随机性能。

## 统计及协议范围

CI以同一个人三位置/三种子内平均后的差为单位，对八人10000次配对重采样，seed20261208；不能把24个传感器位置或3种子当独立人。条件于固定模型与种子，未包含训练折重叠/新种子不确定性；多重探索比较未校正，不声称确认性显著。

所有外层人的全部位置排除训练/验证，被留PAM位置也从全部源训练/验证中排除；UCI腰部21/9人只作源。共同训练统计不使用外层。每折更新数固定为P0已审计胸训练窗数/128向上取整，仅作为事前容量预算，不从被留位置推导特征或调参。每种算法同样更新数和draw数，SDMix仍有额外伙伴输入及全源半径扫描，这是方法成本差异，不声称计算量完全相同。

这检验的是跨人+跨真实位置联合偏移，难于相同位置跨人；不能与S1胸部同位置的64%直接作“方法退化”相减。全部位置都是已见PAM数据，不称独立目标成功。

## 结论与下一步

**本轮没有可靠跨设备突破，不建议据此解封USC-HAD，也不建议进入G4。** 作者线路获得可重跑的完整45通道19类结果，课程两库获得公平六类组外对照；这些成果不替代跨位置失败。

剩余瓶颈：作者原NPY预处理/切窗步幅不可比，尚未达到论文数值；PAM人间异质性与腰/腕/胸/踝局部坐标和活动实施差异；三轴旋转鲁棒性与静态姿态辨识的信息约束；源验证选择只部分改善迁移，未避免类别塌缩。未作因果隔离，不能认定唯一根因或证明所有位置方法无效。

下一轮应先解决可检验的数据/物理问题：核对可合法取得的作者预处理来源，进行源数据的逐人姿态/轴向与语义可辨性审计，并为其设置独立对照，再按新协议决定是否研究源校准/信息表示。不得把单纯延长训练、换种子或再开USC试分当突破；本版144项预算结束后不追加搜索。

保持负责人审核状态；独立目标评测只有在新方案通过源域门禁、许可及标签语义审核且负责人另行批准后才执行。GPU及Windows作者完整矩阵复验NOT RUN；个人报告/PPT NOT RUN。
