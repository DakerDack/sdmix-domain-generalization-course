# P-C0 V1：安装坐标与身体姿态参考可行性审计

**结论：NO — `CALIBRATION_REFERENCE_UNAVAILABLE`。** 在本轮核验的 PAMAP2 发布资料、原始采集论文及当前代码中，尚未建立可核验、部署可获得的胸/腕/踝到人体参考坐标映射，不能据此启动保留静态姿态的固定跨位置校准对照。此结论针对现有资产与约束，不是“任何三轴方法必然无效”或“原采集从未做过校准”的断言。

依据是 [Diagnostic V1 正式审核](https://github.com/DakerDack/sdmix-domain-generalization-course/pull/8#issuecomment-7516580375)，固定基线 `b6704ade983f7c07e72f9f10a33f1f5f0e533408`。本轮仅资料、元数据与代码只读审计；新模型、探针、smoke、信号实验均为 **0**，不修改 D3 失败门禁。机器结论见 [decision.json](../../../artifacts/performance_recovery/pc0_v1/decision.json)。

## 1. 实际核验范围

- [UCI 官方目录](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring)与本地原包中的全部五份 PDF：`readme.pdf`（3页）、`DataCollectionProtocol.pdf`（2页）、`DescriptionOfActivities.pdf`、`PerformedActivitiesSummary.pdf`、`subjectInformation.pdf`。五份解压文件逐字节等于内层 ZIP 对应成员；外/内包 SHA256 与 Diagnostic V1 一致。只读取 PDF 成员及 ZIP 目录，未解析 `.dat`。核验值在 [official_metadata.json](../../../artifacts/performance_recovery/pc0_v1/official_metadata.json)。
- Reiss & Stricker 的原始详细采集论文 *Creating and Benchmarking a New Dataset for Physical Activity Monitoring*（2012，DOI [10.1145/2413097.2413148](https://doi.org/10.1145/2413097.2413148)）：阅读[作者公开全文的网页文本](https://www.researchgate.net/publication/235348488_Creating_and_Benchmarking_a_New_Dataset_for_Physical_Activity_Monitoring)，重点 §2.1–2.4、Table 1。PDF 下载403，未绕过；本次未核验该 PDF 的图像。
- 原作者 Reiss 学位论文 *Personalized Mobile Physical Activity Monitoring for Everyday Life*（2014），[机构全文](https://kluedo.ub.rptu.de/frontdoor/deliver/index/docId/3681/file/_PhDThesis_AttilaReiss.pdf)：§3.3–3.4，印刷页32–36；Appendix B，Table B.2/B.4/B.6。下载 PDF 并检查关键页图像。注意它与此前 PAMAP（有线、足部）协议不同。
- 两页原始 ISWC 论文 [10.1109/ISWC.2012.13](https://doi.org/10.1109/ISWC.2012.13)的 [DFKI 机构条目/摘要](https://www.dfki.de/en/web/research/projects-and-publications/publication/6359)已核实；IEEE 页面受机器人验证限制，**全文 `ACCESS_LIMITED`，不声称完整阅读，也不将其不可访问当作缺失参考的证明**。原始详细论文和同作者学位论文提供了可读的采集依据。
- 进一步核对一个相关腕部轴向文献和一个设备手册镜像，明确保留有限的正证据，详见下表。10个仓库文件的 Git 文本/工作区 SHA256 与行号见 [code_audit.json](../../../artifacts/performance_recovery/pc0_v1/code_audit.json)。

资料定位、访问方式、局限与失败记录分别在 [sources.json](../../../artifacts/performance_recovery/pc0_v1/sources.json)、[retrieval.json](../../../artifacts/performance_recovery/pc0_v1/retrieval.json)。未公开复制第三方全文、图片、个体年龄/身高等资料。

## 2. 参考资格逐项判断

| 核验对象与定位 | 实际可用内容 | 可支持的结论 | 不能据此得到的参考 |
|---|---|---|---|
| 官方 Readme p1，原始详细论文 §2.1，学位论文 §3.3.1（印刷p33） | Colibri wireless；胸部固定装置包含 IMU 与心率胸带；优势侧腕上方、优势侧踝部以绑带固定 | 真实佩戴位置和固定方式有来源依据 | 未给出各人/会话局部 x/y/z 对人体前后、左右、上下的完整矩阵、角度或安装误差；位置名称不定义3D朝向 |
| `subjectInformation.pdf`，学位论文 Table B.4 | 已见共同六类8人中，有1名左优势侧（108），其余为右优势侧 | 不能把“优势侧”写成“所有人右腕/右踝” | 单一左右符号翻转并不能确定完整安装旋转；本轮不镜像、不排除108、不重算旧成绩 |
| 官方 Readme p2；学位论文 Table B.2（PDF p163/印刷p153） | 54列、两个量程加速度、陀螺仪和磁力计；orientation 明确为 `invalid in this data collection`，学位论文表述为关闭 | orientation 不能作为有效姿态输入或校准真值 | 即使字段有有限数、看似归一化或能组成旋转，也不能恢复其测量有效性 |
| 采集协议两页、活动说明p1；原始详细论文 §2.3/Table 1 | 日常活动及休息序列；坐姿允许自行选择/改变，站姿允许谈话和手势 | 六类活动标签存在，具体肢段姿态并未被严格锁定 | 未记录独立 N/T pose、已知多方向静置、安装标定事件及其起止索引；休息/活动0不能补作这些校准事件 |
| ZIP 全目录、Readme p2–3、学位论文 §3.3/Appendix B | 传感器合表及活动标注；Readme解释活动0含过渡、等待及部分拼接 | 有活动级来源与合表说明 | 本发布范围内未识别到有效外部动捕/关节角/人体朝向轨迹、会话级安装矩阵文件；时间对应不是姿态参考 |
| Hoelzemann & Van Laerhoven (2020)，[论文PDF](https://ubi29.informatik.uni-siegen.de/usi/pdf/ubi_iswc2020.pdf)，§3/Fig.1及§4（PDF p2/p4） | 作者称曾与数据作者通信；给出 PAMAP2 腕部默认轴向与 Skoda 的示意和轴交换关系 | **有限的二手默认腕部参考确实存在**，不能概括为“从无轴向资料” | 图中没有胸/踝的完整人体标架、逐人安装误差/校准记录。§4按分类成绩比较轴排列，不能把最佳排列或据此推测的胸腕对应当作独立真值 |
| Colibri-Wireless [手册镜像](https://www.manualslib.com/manual/2424724/Trivisio-Colibri-Wireless.html)，2015-02-24 v1.0，p9–11/p18/p20–21摘要 | 设备具备磁校准、陀螺偏置重置、heading/object alignment 功能 | 厂商设备存在一般校准能力；不能声称设备完全不能校准 | 镜像手册晚于2011采集，不能证明 PAMAP2 使用了哪个固件/对齐模式、保存了什么参数或哪些动作。未取得对应会话记录，厂商功能不等于已发布的人体安装参考 |

手册中磁校准/偏置校准处理的是设备误差；官方6g与16g校准差异说明处理的是量程路径；两者均不能替代设备到人体的安装标定。额外 IMU 通道可以成为另一个经批准的研究输入，但不是现有三轴任务凭空拥有的独立真值。学位论文 Table B.2 的陀螺单位与发布 Readme 还存在度/弧度表述差异；本轮不读陀螺信号、不转换或改动 G1，将来启用必须另行核实。

## 3. 代码与可部署性

[G1 配置](../../../configs/data/stage_a.v1.json)第7行明确为 `native_device_xyz`；[读取代码](../../../src/data/preprocess.py)只取胸部16g加速度。Recovery 的 [位置列映射](../../../src/performance_recovery/data.py)为零基腕4–6、胸21–23、踝38–40（官方一基为5–7、22–24、39–41）；Diagnostic V1 仍只读取时间、活动ID及这九个加速度列，在共同有限支持上分别产生三轴窗口。**“九个列用于配对”不是九轴融合输入**。orientation 在 [字段定义](../../../src/data/audit.py)已标为无效；现有路径没有据此制造人体变换。

窗口均值 DC 是加速度的描述量，不是被独立测得的重力或人体姿态。准静态、偏置可忽略时，重力方向约束倾斜，但单一向量不能确定绕重力的航向。动态时窗口均值还会受身体加速度影响。逐窗把 DC 都对齐到同一方向，可能消掉本来区分姿态的局部倾斜；不能称为“保留绝对坐站姿态的校准”。这是可观测性分析，不是新信号实验。

即使设备到各自肢段的固定安装矩阵已知，腕、胸、踝的肢段朝向与加速度也随动作不同；同一人体的不同点并非静止相连的单一刚体。一个常量旋转通常不能将它们变成相同运动观测。因此 **安装对齐、世界姿态估计、不同肢段活动语义对应是三个不同问题**；局部轴排列不能独自解决后两个问题。

| 可考虑的操作 | 当前资格 |
|---|---|
| 使用有来源的佩戴位置/优势侧元数据，解释已见源域的限制 | YES，不能升级为精确旋转矩阵 |
| 仅凭现有证据建立胸/腕/踝统一身体标架，并声称姿态可迁移 | **NO** |
| 用外层人/目标人的 sitting、standing、协议活动顺序提取“校准段” | 不允许；仍使用了评价侧活动信息，且没有独立标准姿态保证 |
| 用目标分布、混淆矩阵、测试分数筛选旋转/轴排列，或配准目标与源人的完整轨迹 | 不允许；包括无标签目标全库拟合 |
| 预先声明未来每位用户做独立校准动作 | 原理上可成为有条件部署协议；本资产没有合格记录，不能用现有评价段冒充，本轮未采集、未预注册或运行 |
| 用源训练标签学习统计对应 | 可能是数据驱动方法，但不是独立安装真值；D3已失败，不能借P-C0绕过门禁启动训练 |

## 4. 决定、限制与下一步

三个关键条件——全位置安装映射、独立可定位校准段、有效身体姿态参考——本轮均未建立。因此 **不创建可执行固定校准实验配置，不启动模型**；`calibration_preregistration=NOT_CREATED_FEASIBILITY_FAILED`。缺失项在所核验发布范围内成立；未公开或当前受限的资料仍为 UNKNOWN，不能由搜索无结果推出从不存在。

建议先审核 [替代协议资格提案](next_protocol_proposal.md)：优先核查 HHAR 的同一腰部袋中多型号手机，分离硬件差异与明显肢段差异；保留 PAM/UCI 同位置跨人协议作已见开发对照。该提案没有获批、没有新数据下载、没有新训练，也不替代课程冻结六类结果。若未来取得真实安装矩阵/独立校准记录，需另建版本并先行预注册，不能回写本次 NO 或旧失败合同。

P-C0 资料审计完成，技术路线是否变更由负责人审核；PR #8 维持 Draft/Open/Unmerged，USC-HAD `HOLDOUT_NOT_OPENED`，不进入G4。

## 方法来源

本审计应用 `scientific-critical-thinking` 的证据与推断分离流程；来源：Kassis, Timothy; Agarwal, Vinayak; He, Yuhuan; Patel, Darshil; Brueckner, Aubrey M. (2026), *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*, [arXiv:2609.00065](https://arxiv.org/abs/2609.00065)。此为流程引用，不作为 PAMAP2 或 HAR 性能证据。
