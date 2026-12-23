# Replay V6 · DSADS 证据与协议差异

依据 [SDMix 论文](https://arxiv.org/pdf/2206.06629)印刷页 65:6–17、[作者公开代码](https://github.com/microsoft/robustlearn/tree/a9a986f1720569015cff7a48d7f59fe22675e142/sdmix)、[UCI 256](https://archive.ics.uci.edu/dataset/256/daily+and+sports+activities) 和 [本次实测](../../artifacts/replay_v6/inputs.json)。下表的作者路径相对 sdmix/，页码省略 65。NR 表示所查来源没有明确披露。A、B 的具体入口为 [V6](../../src/replay_v6.py) 与 [V5](../../src/replay_v5.py)。

|项目|论文明确内容|外部证据及代码位置|V6 采用值与未解问题|
|---|---|---|---|
|原始版本|9–10 页 §5.1，表 1，DSADS 8 人、19 类|UCI DOI 10.24432/C5C59F，data/a01–19/p1–8/s01–60。作者 datautil/actdata/util.py:19 loaddata_from_numpy 只读 NPY|UCI 压缩包 SHA256 f42ad7744ecf14151c9fa3a86dfb5b24de9d7cb7ffe956ef5de242983459c77e。scripts/audit_full_inputs.py 的 dsads 逐点核对 9120 原段、5130 万值和 45600 条位置标签。作者 NPY 等价性 UNKNOWN|
|位置及通道|11 页表 2、12 页表 3，5 域、各 9 维。没有发布域号到肢体的对照|UCI 文件 1–9 躯干、10–18 右臂、19–27 左臂、28–36 右腿、37–45 左腿。每组加速度 XYZ、角速度 XYZ、磁场 XYZ。作者 datautil/actdata/cross_people.py:27 comb_position 合并为 45 维|按 UCI 文件顺序编号 0–4，保留 9 维。逐编号对齐表 6 是假设，不能确定同名肢体。五方向等权平均与排列无关|
|采样|11 页 25 Hz 下采样说明属于跨数据集|UCI 原生 25 Hz，5 秒 125 行|原采样率，两轨均未重采样|
|滤波、去噪|9–12 页未列出 DSADS 滤波参数|作者读取代码未实施。NPY 上游 NR|不添加滤波器或去噪，不推断设备内部处理|
|滑窗|10 页 §5.2 说三个设置 50% 重叠，12 页表 3 定长 125。图 5(a) 两人每类 120 是跨人证据|UCI 原段每人每类 60 条，不能从跨人图直接推得跨位置窗数。另一个项目 DDLearn 的 load_data/getwin 使用步长 62|A 中 paper → replay_v3.windows，按编号连接同人同类 60 段，步 62，重叠 63/125，末尾丢 59 帧，假设文件连续。B 中 source 使用原段，不跨文件|
|输入归一化|9 页图 4 省略网络 BN。输入标准化 NR|cross_people.py 中 transform 置空，仅转 float，不能追溯 NPY 之前的缩放|两轨均原值 float32，不做逐位置、逐窗或目标 z-score。网络归一化另计|
|重力、动态加速度|分解算法 NR|UCI 给出九轴，未分别提供重力与动态数组|保留直流和轴间差异，未对齐安装坐标。GN 可能弱化整体幅度，组内相对方向仍可编码|
|标签|9–11 页表 1–2，跨位置为 19 类，六类只属跨数据集|UCI A01–19，作者 util.py:19 读取类别、人、位置|编号减 1，标签与位置索引逐项核验，无共同类别过滤。躺卧两类分别保留|
|切分及选点|10–11 页 §5.2，同人跨位置，源 80/20，验证准确率选点，目标全量|datautil/getdataloader.py:53 只注册 cross_people。datautil/util.py:73 每域重新设种子随机打乱。train.py:80 严格大于才替换|A 移植分域随机划分且排列固定为人、活动、时间。B 按人、相对时间、位置分层。均用源域平均准确率首次最高，选点阶段不读取目标预测|
|重叠|论文没有列出逐窗索引|[索引审计](../../scripts/replay_v6_inputs.py) 对每条记录逐帧取集合|A 同人且各域完全同步，每源 14470 个训练窗和 3618 个验证窗在目标位置都有同时窗。源训练与选点共享 358025 个不同帧，3610 个选点窗有交集，2256 个全部帧被覆盖。是本重建实测，作者真实重叠量未知。B 折内三重交集均为零|
|支持数|11 页表 2 每域 1140000，共 5700000，未披露各位置各类窗数|8 × 19 × 60 × 125 正好等于每域帧数，不能当作训练窗口数|UCI 每位置每类 480 原段。A 每位置每类 952 窗，总 18088，训练每类 724–793，完整向量在 inputs.json。B 训练、选点、验证每位置每类 90、10、20|
|卷积与分类|9 页图 4、11–12 页表 3，两个卷积块，核 1×9，FC|network/act_network.py:14 和 network/common_network.py:7，Conv→BN→ReLU→池化，800→256 瓶颈还有 BN，再线性分类|9×1×125，卷积 BN 输入 16×1×117、32×1×50，瓶颈 BN 256。保留公开实现额外瓶颈，公开代码声明的 Dropout 未在该前向调用|
|混合、半径|6 页式 3–6，最大或全类均距。9 页式 11–12，仅混合样本|alg/algs/SDMix.py:37，datautil/util.py:106 随机排列环配对，每对批次抽一个 λ。alg/util.py:99 get_class_r 先求类心，avg 最后取各批均距的最大值|代码口径两轨一致，分母保护采用 V3 半径下限。V4 [公式消融](radius_v4_results.md)单列，不能把 avg 称为式 5b|
|损失与预算|8 页式 7–10，12 页 Adam、0.01、衰减 0.0005、150 轮、每域 32、三次。公布 α、top、γ 搜索范围|loss/margin_loss.py:43 概率差、分母梯度范数 detach、截断。alg/opt.py:22，train.py:40|保留公开损失，按最小域换算更新。α=0.2，top=1，γ=10000，avg/L2。种子、样本顺序、原论文逐方向最优超参和半径类型 NR。无需借用四条跨人命令。12 页搜索未重做，17 页图 9 为跨人|
|评估时机|11 页按源验证选择，13 页表 6 报 Accuracy|alg/modelopera.py:12 eval 恢复 train，train.py 每次检查遍历全部域|V6 不为模拟作者 RNG 而轮询目标。CPU 快照、单进程加载、V3 半径加速、随机数消耗均可能与原运行不同。训练与外留计分分开|

## 恢复路径和证据强度

[作者项目页](https://microsoft.github.io/robustlearn/sdmix/) 两条 Azure 链接均返回 409，存储账户禁止公开访问。再次检查 robustlearn 的 sdmix 目录、Releases 和相关公开 issues，未找到可核验的 SDMix 跨位置数据包或划分索引。[Issue 70](https://github.com/microsoft/robustlearn/issues/70)涉及同仓其他项目，不能当作 SDMix 发布。另查到 [DDLearn 处理代码](https://github.com/microsoft/robustlearn/blob/e8318b68e04590bff7ffdc2ca230abfdb8555d71/ddlearn/data_preprocess/deal_dsads.py)，本轮记录其 SHA256，仅用作步长和边界假设的依据。UCI 原始记录与重建数组可复核，论文实际 NPY 及位置任务最佳配置仍需作者发布或授权提供。未发送外部邮件，未尝试绕过存储权限。

[历史核查](../../artifacts/replay_v6/history.json)分列本地 SHA256、换行规范化后的 Git 文件 SHA256 与 GitHub blob 标识。V4 新增 20，V5 新增 18。首次核对本地 result 与公开训练日志时发现汇编阶段追加 stdout，改为先逐行核对终端原文再比较其余字段。9 个目录中 54 份本地证据齐全，9 个检查点按源选点复核，27 张独立源位置矩阵逐样本重放一致。
