# Performance V2：P2 独立评测预注册合同（失败封存，待审核）

**DEVELOPMENT_FAILED / P2_NOT_APPROVABLE / HOLDOUT_NOT_OPENED。五类 V2 是 post-G3 exploratory development；不能与六类 V1 直接相减。** 本文封存本轮源开发和未来一次性独立确认条件，不授权获取 USC-HAD 真实数据。81项固定源开发全部真实执行，三个创新候选均未通过事前资格条件，**没有选定创新方法，不能批准独立评测**。

机器合同：[final.candidate.json](../../configs/performance_v2/final.candidate.json)，SHA256 `67578df45418b188f99d6d40ffc55a71c20bedaff181a4075989e8bcf4630165`；固定科学提交 `e3b68fbbf42fa52838dec23f2cc0c7523011b3da`。根 `status=FROZEN_FOR_REVIEW`、`gate=P2_REVIEW_PENDING`、`development_qualified=false`、`selected_candidate=null`、`target_license=UNKNOWN`。只绑定已完成的4基线×3种子pooled checkpoint指纹以保存证据，不是获准执行的评测矩阵。完整 [开发结果](results.md) 和 [事前逐项判定](../../artifacts/performance_v2/dev/summary_v1/summary.json) 一并交审。

R1双向平均开发收益为−3.92pp；R2/R3虽分别为+35.75/+31.71pp，但出现standing/sitting极低召回及pooled源验证超限退化。按登记停止规则，冻结失败，无追加调参、换种子或USC试探。后文是已登记的隔离/统计边界，**不是本轮P3启动许可**；若未来提出新研究，须另立版本并先审核，不能把本失败合同直接改成通过。

## 问题、语义与数据边界

研究检验固定物理表示或源旋转增强是否提高未见设备/佩戴位置的五类活动泛化。UCI-HAR、PAMAP2 已在 V1 使用，现为开发源；源验证和相互跨库诊断均为探索证据。USC-HAD 是未访问的独立确认候选，不能承诺 70% 或任何正结果。

标签对照及所有排除规则见 [P0 审计](audit.md)。正式输出 id=0..4，分别 walking / upstairs / downstairs / sitting / standing。UCI 原 id=1/2/3/4/5；PAMAP2=4/12/13/2/3；USC 文档=1/4/5/8/9。USC walking 仅原 1 的直线前行，排除 2/3 转圈；排除 6/7/10/11/12，sleeping 从不合并 lying。源库亦排除 lying 及其他非五类活动。五类定义不得因开发分数或独立结果而更改。

源数据保持 G1 25 Hz / 64 点 / m/s² / 原始设备轴 / 抗混叠配置和用户划分，五类视图另存。训练仅用 UCI 官方 train 21 用户与 PAMAP2 101/102/103/104/105/108；验证为 UCI 官方 test 9 用户与 PAMAP2 106/107。完整用户名单、记录及原始支持 SHA 由 P0 清单封存。UCI record_id=unknown 的限制保留；其官方 50% 重叠窗只在同一用户集合内，不拆成跨集合随机窗。源 ZIP 必须重新 SHA 验证；源码、原协议与 V1 结果不改。

## 固定模型与开发选择

开发配置为 [development.v1.json](../../configs/performance_v2/development.v1.json)，首次事前登记提交 `2f9a5f4424a97c4b2325bc5a5df48a0818fd06a1`。合成测试、源 smoke 之后，运行9方法×3种子×3源模式的完整81项矩阵。smoke 单轮不用于选择。每个正式运行固定20轮、不早停，源验证 Macro-F1 最大的最早 checkpoint；单源不使用另一库选 checkpoint，pooled 对两库源验证 Macro-F1 等权。旧 G1/G2/G3 不重新优化。

公平基线 B0-ERM / Mixup / SDMix / SDMix-A+B 均为三轴五类重新训练；最终用 pooled 模式全部源训练用户，不包含任何源验证用户。选中的创新候选也使用同样 pooled 训练用户、20轮、种子7/17/27。单源模式仅用于开发诊断。不给选中方法增加训练轮数、样本、类别权重或源验证重训。

所有模型共用两层 Conv1d（16/32，kernel9）/BN/ReLU/MaxPool，64维线性瓶颈，五类线性头；Adam lr=.001/wd=.0005、batch128、α=.2、marginγ=1/top-k2。A+B 的分位数.9/shrink10/momentum.8/same-class-pair.5保持开发配置。R1/R2/R3 的固定数学、参数容量与归一化差异见审计；各变换都在物理单位上先计算，之后只用训练源拟合统计。训练旋转 RNG 独立 seed+3000，QR 高斯旋转经符号/行列式修正产生 Haar SO(3)，每 epoch 每训练窗一矩阵，同轮半径与混合使用同一增强视图。推理不随机旋转，不拟合跨目标样本统计。

事前选择规则逐项执行于 `summarize.select_candidate`；平均双向开发收益≥2pp、两方向均非负、每方向≥2/3种子提高、所有类的平均召回≥.05、pooled每库源验证下降≤5pp，才能入选。R1/R2/R3 按平均收益选一个，平局按登记顺序。完整负结果与不合格原因一起封存。没有符合者则 **DEVELOPMENT_FAILED / P2_NOT_APPROVABLE**，本版本停止，不能换种子或偷看 holdout。

## 独立目标保管与物理转换（仅批准后执行）

官方来源：[USC-SIPI 页面](https://sipi.usc.edu/had/)与[Zhang/Sawchuk 2012 论文](https://sipi.usc.edu/had/mi_ubicomp_sagaware12.pdf)。只查文档；论文描述14人、100 Hz、g、右前髋部 MotionNode、每人每活动5个 trial、MATLAB `.mat`。没有打开数据压缩包、原始信号、真实标签/受试者分布或模型预测。官方公开下载不等于已确认再分发许可；当前许可 **UNKNOWN / REVIEW REQUIRED**，不把 ACM 论文版权当数据许可。

独立保管员须先取得负责人对 P2、语义及合法使用条件的显式批准，再下载官方包并保存 URL/时间/字节/外层及成员 SHA256、版本、原始 inventory 与许可证据。保留所有14用户、事先定义五类的全部可用5次trial；不能看分数后删人、删trial、删类别。预期 14×5×5=350 个相关trial，这是论文协议期望值，不是本次观察计数；缺失/重复/意外 schema/单位须停止并报告，不能静默改变合同。

保管员核实文档的 activity/subject/trial 与 MAT 字段一致，确认三轴加速度通道和 g 单位；本文没有用真实文件验证字段顺序。若实际格式/单位与文档不符，停止并经审核另立合同，不能猜测。每 trial 独立、不得跨 trial/活动/缺测/时间断点滤波；三轴 g×9.80665；100→25 Hz 使用与 G1 相同201-tap FIR（cutoff11.25Hz、Kaiser8.6、reflect）；64点窗、32点步长，要求完整256个原始点支持，不插补非有限数据、不填补短trial，不根据预测筛窗。NaN/不连续片段切断，256点以下明确记排除原因；缺少可核对时间戳则以文档固定100Hz样本索引记时，不伪造测得采样率。仅导出 `[N,3,64] float32` m/s²、`y int64` 五类、命名空间 subject_id、trial原始支持与排除清单，绝不拟合目标归一化。保管员对预期 inventory、映射、完整性与排除独立签字。

原始数据、NPZ、checkpoint 与个人元数据不进 Git。许可未明确前不再分发原始文件。源训练权重保存在忽略目录，合同只公开 SHA256；独立评测保存机器可核对 custody 清单指纹。目标入口本次无下载器，未加入自动/手动真实目标 CI。

## 一次性执行门禁

源开发通过不等于批准。候选合同根状态保持 `FROZEN_FOR_REVIEW`、`P2_REVIEW_PENDING`、`target_license=UNKNOWN`。负责人须批准另存新 approved 合同（不覆盖待审快照），其 `gate=G3_5_APPROVED`、`status=FROZEN_APPROVED`、许可 ACCEPTED，另给批准人、合同 SHA、custody SHA、许可依据与语义接受记录。所有代码和15个模型（4基线+1候选，全部3种子）哈希必须一致。

入口 `python -m src.performance_v2.holdout` 必须同时给批准记录与 `--unlock-holdout G3_5_USC_HAD_ONCE`；门禁先拒绝待审合同，再核代码/模型/完整性，全方法同一目标 bundle、一次整批输出；不能先运行一个后按结果决定剩余方法。输出目录以 exclusive create 作为一次性账本，开始后即使失败也保留 FAILED 及全部可用证据；不可删账本换路径重跑，任何重试必须负责人新决定并记录是否已观察结果。这个应用层账本不能阻止有文件系统控制权的人绕过，故仍需独立保管与人工审批。

示例仅供将来批准后使用，**本次不得执行**：

```text
python -m src.performance_v2.holdout --release <approved-contract> --approval <owner-approval> --custody <custody-manifest> --bundle <sealed-physical-npz> --model-root <frozen-source-model-root> --output <new-one-time-ledger> --unlock-holdout G3_5_USC_HAD_ONCE
```

## 指标、估计量与停止

主指标为所有合法目标窗、固定五类 Macro-F1（缺类F1=0），次指标 Balanced Accuracy（有支持类平均 recall）、Accuracy、每类 P/R/F1/支持数、每受试者、混淆矩阵、预测分布。三个源训练种子的总体指标分别报告及均值±样本SD（ddof=1），百分比显示不改变指标定义。资源包括实际训练秒数、参数、checkpoint字节、包含固定变换的批推理μs/窗；不能称在线单窗延迟。

预声明唯一主比较：所选创新−B0-SDMix；其余基线比较为描述。统计对象另定义为“受试者内先平均三种子F1，再对14名受试者等权求差”；以受试者为配对单位10,000次bootstrap（seed20261208）给95% percentile CI。此CI不是整体窗口Macro-F1差的CI，不包含新种子不确定性。重叠窗、trial、三个种子不作为独立受试者；只有14名受试者的外推限制必须披露。

目标出现失败、无改善、塌缩、类别缺失或宽CI都保留；不能回流选型、重训、挑用户或重做“最终”评测。新一轮研究必须新版本和新的独立检验条件。目标许可、完整性、源开发稳定性或审核任一不满足则 **NOT RUN**。本任务到 P2 即停止，不修改 V1 正式结论、不做个人报告/PPT。

## 当前可执行的源开发复现（不含holdout）

在仓库根目录、新的干净checkout运行；本轮科学提交为`e3b68fbbf42fa52838dec23f2cc0c7523011b3da`。实际源开发使用Windows/Python3.13.3/torch2.8.0+cpu，CI使用Ubuntu24.04/Python3.13.7，科学依赖相同；完整本机依赖与CPU记录在证据目录。不同硬件重跑可能有数值差异，应保留新run，不拼接替代本轮证据。PyCharm将工作目录设为仓库根，选择安装下列依赖的解释器。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python -m pip install --index-url https://pypi.org/simple -r configs/models/requirements-b.txt
python -m unittest discover -s tests/performance_v2 -p 'test_*.py' -v
python -c "from pathlib import Path; from src.data import acquire; acquire.OUTPUT=Path('.tools/v2-replay/acquisition'); acquire.acquire('uci_har'); acquire.acquire('pamap2')"
python -m src.performance_v2.data --output .tools/v2-replay/p0.json
python -u -m src.performance_v2.train --mode pooled --smoke --output .tools/v2-replay/smoke
python -u -m src.performance_v2.train --mode uci_only --output .tools/v2-replay/formal/uci_only
python -u -m src.performance_v2.train --mode pam_only --output .tools/v2-replay/formal/pam_only
python -u -m src.performance_v2.train --mode pooled --output .tools/v2-replay/formal/pooled
python -m src.performance_v2.summarize --runs .tools/v2-replay/formal --output .tools/v2-replay/summary
```

Linux可用`python3.13 -m venv .venv`及`source .venv/bin/activate`，其余Python模块命令相同。各命令失败应立即停下保留输出；输出目录不可复用覆盖，正式三模式必须在同一干净commit运行。单独smoke或测试日志不可当成81项完成。未来额外真实源重跑是复现，不授权用新分数改变本版候选规则。
