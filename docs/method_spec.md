# 阶段 B 方法规范与源域预实验

状态：算法、扩展和首轮真实源域消融已运行，G2 待审核，阶段 C 未启动。负责人已于 2026-12-04 授权按原定计划启动 B。G1 数据、映射、切分、单位和滤波设置保持冻结。

## 依据和实验线

论文：[SDMix, IMWUT 2022](https://arxiv.org/abs/2206.06629)。作者代码固定为 [microsoft/robustlearn a9a986f](https://github.com/microsoft/robustlearn/tree/a9a986f1720569015cff7a48d7f59fe22675e142/sdmix)，MIT。第三方源码只保留在被忽略的 `original/` 下；不复制进入项目公开源码。以 [author_check.py](../src/training/author_check.py) 重新获取、校验、比对和运行。作者数据 NPY 可用性、官方原包重建和 CPU 最小训练单独记录，不能代表原论文完整准确率复现。

课程实现位于 [sdmix.py](../src/algorithms/sdmix.py)，复用 G1 `load_source()`、训练统计标准化和 RF 的六类指标函数。对每个迁移方向只加载对应源数据。两个方向的源验证可用于各自模型选择，不能把其中一个方向的源指标解释为另一个方向的目标成绩。原始数据、权重和运行缓存不提交 Git。

## 原方法及边界处理

设源训练用户为域 d，编码器输出为 z，类 c 的质心为 μ_dc。每个 epoch 前以当前模型的 eval 模式对全部源训练样本计算 R_dc=max ||z−μ_dc||₂，禁止用验证样本估计半径。混合输入为 λx_i+(1−λ)x_j，λ~Beta(0.2,0.2)；语义标签第一项权重为 t=λR_di,yi/[λR_di,yi+(1−λ)R_dj,yj]，第二项为 1−t。先按两半径最大值缩放避免溢出。分母为零时回退 t=λ；零半径允许存在。缺失域类别回退到训练集同类的池化半径，全训练集也缺该类时回退到全局半径；配对不产生不存在的标签。

Large-margin 采用作者实际发布的 `avg_top_k`：softmax 概率差 Δ=p_y−p_other，top_k=2，梯度距离 δ=mean_k[Δ_k/(stopgrad(||∂Δ_k/∂z||₂)+1e−8)]。每个硬标签的损失为 relu(γ−max(δ,−3γ))−γ，γ=1；按语义权重加权两个硬标签损失。损失可以为负。作者用 softmax 概率、截断与停止梯度；这与仅照论文公式写普通 hinge、或额外加交叉熵并不等价。[author_check.py](../src/training/author_check.py) 对未修改作者 loss 同时比较数值和分类器梯度。

## 实质扩展（团队课程实现，不宣称学术首创）

A：使用距离的 0.9 分位数替代最大值，并按样本量收缩。Q_dc 为域类分位数，Q_c 为训练集同类池化分位数，n_dc 为数量：R'_dc=n_dc/(n_dc+10)·Q_dc+10/(n_dc+10)·Q_c；第一个 epoch 不平滑，后续以 0.8R_old+0.2R'_dc 更新。假设少量异常窗和小域类的最大值不稳定；若异常点代表真实类范围，分位数可能损失有效语义范围。缺失类直接用 Q_c。

B：对每个训练锚点，从其他源训练域均匀选择伙伴域，以 0.5 概率选择同类，否则从该域可用的异类中均匀选类，再从该类均匀选窗。所需类不存在时退回该域可用类别。基准混合从所有其他域的窗口池按经验频率抽样；B 改变伙伴域/类分布而不改变锚点、λ、更新数或模型大小。假设可以降低大域和常见类对伙伴的支配；极少类/噪声标签也可能因此被过度采样。仅一个训练域时拒绝跨域配对。

A+B 组合；源域预实验保留 A-only、B-only、A+B 及全部失败/负结果。未取得真实日志前不报告有效性。

## 统一预算与作者偏差

所有课程深度方法使用两层 Conv1d（3→16→32，kernel=9）、BN、ReLU、2 倍池化、64 维线性瓶颈、六类线性分类器。64 点输入对应末层 32×10。Conv1d 等价于作者高度为 1 的时间卷积；输入通道/长度、瓶颈和训练协议为课程适配，不是 DSADS 作者默认配置。

共同使用 Adam、lr=0.001、weight_decay=0.0005、batch=128。每个 epoch 的锚点遍历全部源训练窗，每步从其他域池抽伙伴。ERM 不混合；普通 Mixup 使用 λ 标签；semantic_mixup 使用 t 标签+CE；margin_mixup 使用 λ 标签+margin；SDMix 使用 t 标签+margin；A/B/AB 在 SDMix 上增加对应模块。所有方法统一更新数和源验证最佳 Macro-F1 选择（并列取最早 epoch）。作者的域均匀批次、256 维 BN 瓶颈、DSADS 超参、随机窗验证和持续目标输出均未作为课程默认方案照搬。RF 特征/分组 CV 单独沿用 G1。

[预实验配置](../configs/experiments/stage_b_pilot.v1.json) 在运行前固定：两个方向各 8 方法×种子 7×5 epoch。它是预算和实现验证，不是三种子正式目标实验。每个方向从 A/B/AB 选源验证 Macro-F1 最高者作为建议扩展，平局按 A、B、AB 顺序；仍保留所有消融。正式阶段计划固定种子 7/17/27，完整预算需据首个 epoch 的实际资源量测冻结。阶段 B 只准备最终评测契约，不运行目标测试。

## 验证与失败记录

测试命令：`python -m unittest discover -s tests/algorithms -p 'test_*.py' -v`。包含公式、零/缺类、权重归一、边界损失、梯度、配对分布、开关退化、固定种子端到端训练与目标选择拒绝；CUDA 测试只在有设备时运行，否则明确 SKIP。CPU 是当前预声明参考环境，不能将 CPU 通过写成 GPU 一致性通过。

开始时本机依赖未安装，首次算法测试为 FAILED（缺 NumPy），不构成算法验证。原始 raw.githubusercontent.com 连接被重置后改用公开 GitHub Git 数据 API 获取作者快照。Windows 默认临时目录受沙箱限制的数据测试失败属于运行权限问题，需在工作区临时目录或获准的环境重跑。第三方快照 README 引用的图片不在最初代码快照中，导致本地全目录链接检查失败，需补齐快照资源或在干净检出中检查；不改变已验收 G1 代码。

后续实际状态：正常权限下 G1 20 项测试通过；固定作者 commit 的图片已补齐，G0 链接检查通过。本机 PyTorch wheel 下载超时（35.4/241.3 MB，约 46.5 kB/s），没有将本机环境记为成功；使用干净云端 CPU 环境完成验证。首轮 run `47327754765` 的数学/整合测试通过、GPU 测试明确跳过，总覆盖率 89%，两个独立源域各八方法全部完成；官方 DSADS 原包重建及三步作者训练通过，未修改作者 loss 的数值与梯度比对最大差为 0。[B 交接](handoff_B.md)汇总完整分数和限制，[正式配置](../configs/experiments/stage_b_final.v1.json)固定后续预算与评估契约。

UCI-HAR 源验证上 Mixup 高于 SDMix 和三个扩展；PAMAP2 源验证上 A 高于 SDMix。按预声明规则推荐的扩展分别为 A+B 与 A，但这不代表它们都优于原方法，也不代表目标结果。未改变预声明候选或删去负结果，正式阶段仍保留全部八方法。完整论文准确率、GPU 一致性、三种子正式目标结果均为 NOT RUN。

## G2 审核修复：冻结与批准分别检查

[PR #2 最新技术审核](https://github.com/DakerDack/sdmix-domain-generalization-course/pull/2#issuecomment-7411089977)指出，`status=FROZEN` 只表示实验配置被冻结，不表示 G2 正式批准。预测入口现要求同时满足 `status=FROZEN` 和 `gate=G2_APPROVED`；待审核、缺失、未知或拒绝状态一律在读取 checkpoint/目标 NPZ 前拒绝，命令行不提供绕过开关。当前仓库正式配置仍为 `G2_REVIEW_PENDING`，只更新预测代码的 SHA256 绑定，训练配置、方法选择、统计方案与原有证据不变。旧配置原始字节保存在 [release_before_fix.json](../artifacts/pilot/g2_review_fix/release_before_fix.json)，原始 SHA256 不变。

自动测试的 `G2_APPROVED` 只存在于测试内存对象，获批路径仅使用合成数组或模拟读取；不代表本项目已批准，也不触碰真实目标数据。未来正式批准必须由负责人在独立审批记录/提交中明确授予，再按既定接收流程交接；不能仅为运行预测而手动改状态。

## 阶段 B 增量：source-only CORAL（预声明）

负责人已在 [追加决定 7435733074](https://github.com/DakerDack/sdmix-domain-generalization-course/pull/2#issuecomment-7435733074) 授权第九个 CORAL，对应 [任务书](../tasks/stage_B_coral_codex_prompt.md)。原八方法 `ae752e0` 的审核与独立接收保持有效，新增实现需增量审核/接收。v1 配置原字节保留，新九方法候选为 [stage_b_final.v2.json](../configs/experiments/stage_b_final.v2.json)，仍 `FROZEN` / `G2_REVIEW_PENDING`。

依据 [Deep CORAL §3.1](https://arxiv.org/html/1607.01719v1#S3.SS1)，在本项目中改为仅对齐源训练用户域。设本 batch 瓶颈特征 Z_g∈R^(n_g×d)，d=64，C_g=(Z_g−mean(Z_g))ᵀ(Z_g−mean(Z_g))/(n_g−1)。有效域集合 V={g:n_g≥2}，域对 P={{g,h}:g,h∈V,g<h}。L_align=mean_{P} ||C_g−C_h||_F²/(4d²)，L=CE(logits,y)+λ L_align。分类 CE 覆盖全部源训练锚点；协方差只使用本 batch 的有效源训练用户，不包含源验证或目标。无特征均值对齐、无矩阵求逆、无目标无标签输入。

λ 在任何 CORAL 实验前固定为 **1.0**，不比较候选、不根据源验证重选权重。九方法共用原 CNN（26118 参数）、Adam、batch=128、源训练窗遍历及源验证最佳 Macro-F1 checkpoint 选择。正式预算仍 20 epoch×种子 7/17/27；新 [源预实验](../configs/experiments/stage_b_coral_pilot.v1.json) 预声明九方法同一 runner、种子 7、5 epoch，[真实 smoke](../configs/experiments/stage_b_coral_smoke.v1.json) 为 CORAL 单独 1 epoch，单独目录保存，不能混为额外正式训练预算。CORAL 不做 Mixup 配对或语义半径估计；原八方法计算路径保留。

边界：n_g<2 的域不估计协方差；少于两个有效域（含空 batch）返回与特征计算图相连的零正则，分类项照常。奇异协方差有效且不加逆/抖动。非有限特征、无特征维、错位或非 int64 域 ID 及非法损失权重拒绝；非有限总损失/梯度仍由共同训练入口拒绝。自动测试覆盖手算协方差、域平移不变、同协方差零损失、正惩罚、有限非零梯度、空/小/缺域、零权重退化 ERM、实际源训练接口与新版本保护。

本地 PyTorch 环境仍未安装成功，运行采用先前固定的云端 CPU 环境。先提交新增测试并观察未实现的预期失败，再实现并执行完整回归。运行前不报告成绩；所有真实源结果、失败和约束会追加到增量交接记录。历史 1.71 pp、独立接收 3.44 pp 的跨 runner 波动保留；本轮九方法同机源预实验不用于更改首次团队扩展选择。
