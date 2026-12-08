# Performance V2：P0 数据与瓶颈审计

本研究是 **post-G3 exploratory development**，五类 V2 与六类 V1 不可直接比较。基线为 `818948c5ce45fca636d2cc12695978a13559e5f7`；原 54 次源训练、60 组目标评测及负结果均保留。USC-HAD 状态为 **HOLDOUT_NOT_OPENED**。

## 输入的实际数据流

| 环节 | UCI-HAR | PAMAP2 |
|---|---|---|
| 原始文件 | `train/test/Inertial Signals/total_acc_{x,y,z}_*.txt`，每行官方 128 点窗 | `Protocol/subject*.dat`，不使用 Optional |
| 通道 | total acceleration，包含重力；不是 body_acc 或 561 维特征 | `src/data/audit.py:PAM_CHEST['16g']=slice(21,24)`，零起始列 21–23，即一日起始列 22–24，胸部 ±16g 三轴；不混用 ±6g |
| 单位/位置 | g × 9.80665 → m/s²，腰部手机 | 原文件 m/s²，胸部 IMU；不能把 ±16g 量程当单位再乘 g |
| 坐标 | 原生 xyz；公开描述不足以证明与人体/另一设备共享完整坐标框架 | 原生 xyz；原文件 orientation 标为无效；禁止推测后交换轴 |
| 重采样 | 每个官方窗独立 50→25 Hz，128→64 | 在同一活动、时间连续、三轴有限的片段内 100→25 Hz |
| 滤波 | 继承官方噪声预处理；代码额外抗混叠 FIR，保留 DC/重力 | FIR 后 64 点窗、32 点步长；对应原始支持 256 点、128 点步长 |
| FIR | 两库固定 cutoff 11.25 Hz，Kaiser β=8.6，半长 1 s，reflect padding；101/201 taps，`resample_poly` | 不跨活动、NaN 或 dt∉[.005,.015] s 边界 |
| 分组 | 官方 train/test 分别作为源训练/验证，21/9 名不同用户；record_id=unknown，不能伪造连续记录 | 使用 G1 seed=7 的 6/2 名用户分组，同一 Protocol 记录不跨集合；109 无共同类别，不纳入 |
| 旧归一化 | 源训练窗逐轴总体 mean/std，包含重叠窗的重复权重；只用于原协议 | 原实现同左；不能把这种轴相关变换称为旋转不变 |

溯源：[UCI 官方文档](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)、[PAMAP2 官方字段](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring)、冻结实现 `src/data/{audit,preprocess,source,protocol}.py`。官方数据页说明不提供两套设备之间可直接采用的完整刚体旋转标定。

## 五类开发协议（开发前固定）

| V2 id/语义 | UCI 原 id/定义 | PAMAP2 原 id/定义 | USC 文档候选 id/定义 |
|---|---|---|---|
| 0 walking | 1 WALKING | 4 walking | 1 walking forward，直线前行 |
| 1 upstairs | 2 WALKING_UPSTAIRS | 12 ascending stairs | 4 walking upstairs |
| 2 downstairs | 3 WALKING_DOWNSTAIRS | 13 descending stairs | 5 walking downstairs |
| 3 sitting | 4 SITTING | 2 sitting | 8 sitting on chair，允许坐时小动作 |
| 4 standing | 5 STANDING | 3 standing | 9 standing，论文包括站立交谈 |

开发读取复用只读 G1 source API，再排除统一 id=5 的 lying，不改变 G1 配置、原窗口、标签映射或划分。两库全部其余原活动、非有限窗、短片段、过渡标签仍按 G1 排除；不按指标删用户或困难类别。窗口元数据、类/用户/记录计数、物理数组及切分 SHA256 将由真实 P0 运行写入新增开发证据。UCI 记录未知这一限制继续存在，用户完全隔离避免同一人的重叠窗跨集合。

USC 的 2/3（转圈行走）、6/7（跑/跳）、10（sleeping）、11/12（电梯）全部排除；sleeping 不等同 lying，转圈不等同直线行走。[官方页](https://sipi.usc.edu/had/)链接数据压缩包；[原论文 §3/Table 3–4](https://sipi.usc.edu/had/mi_ubicomp_sagaware12.pdf)描述 100 Hz、右前髋部 MotionNode、g 单位、每人每活动 trial 的 `.mat` 文件及标签元数据。这里只查文档，没有访问下载包、信号或目标统计。官方页未给明确数据许可，论文版权许可不等于数据再分发许可：**许可与真实格式完整性待独立保管员审核**，不自动换第三域。

## 可证伪假设及控制

| 假设 | 检查与反证条件 | 边界 |
|---|---|---|
| H1：原三轴对刚体旋转敏感 | 在源验证施加预先固定 SO(3) 矩阵，对比 B0、R2 与 R3 的 F1/预测变化；若 B0 不降或增强无效则不支持 | 不能由合成旋转证明实际设备失效因果 |
| H2：DC 重力方向造成静态类别捷径 | R1 每窗均值 ĝ 与残差 a−ĝ；R2 丢弃方向；检查 sitting/standing 召回是否退化 | 窗均值不是经验证真实重力，持续加速会偏置 |
| H3：位置改变不只是旋转 | 三轴模长在纯旋转下应不变；同模长但时间/幅度改变的合成反例不会被表示消除 | 佩戴点改变有转动、平动及软组织差异，旋转增强不保证解决 |
| H4：轴置换/双反号应满足数学性质 | 合成 cycle_xyz、flip_xy 属 SO(3)，范数/投影不变、R1 等变；单轴反号是反射，不能混称随机 SO(3) | 反射仅数学单测，不混入训练旋转 |
| H5：静态语义可能不可辨识 | 常值等模长向量在 R2 中完全相同；若 sitting/standing 单类塌缩则失败 | 不通过删类或用目标标签恢复姿态 |

## 公平矩阵与事前选择

配置：[development.v1.json](../../configs/performance_v2/development.v1.json)。固定 7/17/27、20 epochs、Adam lr=.001/wd=.0005、batch128、相同 CNN 16/32/64 瓶颈；只改五类输出。B0 的 ERM/Mixup/SDMix/SDMix-AB；R1=均值重力向量+运动残差（6 通道）；R2=[|a|, (a−ĝ)·û, |(a−ĝ)⊥|]（3 通道）；R3=每源训练窗独立 Haar SO(3) 旋转+SDMix。R0 isotropic SDMix 是 R3 必要归一化控制，R2 ERM 是表示与损失消融，不作为额外搜索方法。

R3 使用源训练物理信号的单一 RMS 尺度、零偏移，保证旋转可交换；R0 同此。其余方法在物理表示后拟合源训练逐通道 z-score。R1 增加的只是首层 432 个权重：26,485 对 26,053 参数（+1.66%）；骨干宽度/层数、优化器与预算相同，披露而不伪称容量完全一致。R2 旋转不变，R1 等变；两者均是固定单窗算子，不依赖标签或跨窗目标统计。

先合成单测 → 1 epoch 真实 smoke（不选型）→ 9 方法×3种子×3模式（uci_only/pam_only/pooled）=81 次全源开发训练。单源模式只用该库源验证选 checkpoint，再对另一已见库的验证用户作探索诊断；pooled 只合并两库训练用户，按两库源验证 F1 等权选 checkpoint。源验证可用于开发选择，不是新的无偏测试。保存全部 epoch、各类/受试者/混淆矩阵/预测分布、时间/参数/推理成本与失败。

选择仅在 R1/R2/R3 内按双向开发平均 F1 排序；相对 B0-SDMix 平均≥2pp、每方向均值不负、各方向至少2/3种子提高、每方向种子平均每类召回≥.05、pooled 每库源验证下降≤5pp。否则 **DEVELOPMENT_FAILED**，不再调参，也不解封 USC。完全相同时按配置顺序。固定旋转压力测试仅诊断，不额外挑矩阵或 checkpoint。

## 当前状态

P0 源码/文档及真实源数据审计已执行。新增 [完整 P0 清单](../../artifacts/performance_v2/dev/p0/p0_sources.json) 封存数组/标签/元数据/用户划分 SHA256 和类计数：UCI 训练/验证5,945/2,410窗（21/9用户），PAMAP2 4,371/1,369窗（6/2用户）；分别排除lying 1,944和1,459窗。UCI ZIP=`c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031`，PAM ZIP=`76b3580bd5a804121f507717cb498c66a312ef5c774f4a78ac470e6558add352`，均重新计算与G1一致。

17项V2合成单测 PASS、覆盖率84%；9候选的真实双源1 epoch smoke全部 PASS，干净科学提交 `ce3670f93e3fc953821954688a312794174a113b`，每种26,053参数（R1为26,485）。单轮训练/选择实测约0.76–2.18秒（Windows CPU2线程）；固定81项矩阵预算可执行。原始日志与全部smoke指标保存在新增证据目录；此smoke不参与选择。PAM下载曾900秒超时，重试成功，不能隐藏这项工程成本。合成旋转消除的是方向，不是安装位置造成的幅度/时序变形。

完整三种子源开发已执行并封存：81/81运行成功，9方法/对照×3种子×3模式，见 [结果与失败分析](results.md)。单源模式总墙钟375.35/273.63秒，pooled为637.39秒；逐轮训练/选择合计1087.53秒，其他源解析、压力评估、保存/散列等合并开销198.84秒，未单独profile各项。A+B配对计算更慢，当前小CNN不需要GPU也能完成矩阵；主要科学瓶颈是去方向后静态姿态可分性与跨位置变化的权衡。不能由这些结果证明全部V1失效根因。

R1/R2/R3均未达到完整预注册可靠性条件，状态 **DEVELOPMENT_FAILED / P2_NOT_APPROVABLE**，不继续搜索。GPU/独立目标评测/个人报告/PPT 均 **NOT RUN**；不能从此审计、smoke或已见源开发成绩宣称已经改善独立跨设备泛化。
