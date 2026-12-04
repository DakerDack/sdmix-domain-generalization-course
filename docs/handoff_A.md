# 阶段 A 交接记录

> **资源获取、环境配置和数据审计已完成。预处理协议待负责人确认，G1 未验收。**
> 记录日期为 2026-12-04（Asia/Shanghai）。当前分支为 `stage-a`，审计开始时的基准提交为 `2bbee4005597d34464581b7cc8f5262484ae4dfd`。交付提交以检出后执行 `git rev-parse HEAD` 为准。候选配置 `configs/protocol.v1.json` 的 SHA256 为 `bdc3169ce38e84a3ddb17165775c2cc699e88ba5ad1dda9964200ce6dd5d1e49`。

## 执行结果与复现命令

G0 已由接收方审核。[仓库验收记录](g0_acceptance.md)保留。初始化时的个人工作站日志含本机路径，作为本地证据保存在 `artifacts/data_manifest/initialization_20261204/`。成员 A 的实现边界见[阶段 A 任务书](../tasks/stage_A.md)。

PowerShell 在项目根目录执行：

```powershell
python -m venv .venv
$stagePython = '.\.venv\Scripts\python.exe'
& $stagePython -m pip --isolated install --index-url https://pypi.org/simple --no-cache-dir -r configs/data/requirements-audit.txt
& $stagePython -m pip check
& $stagePython -m src.data.acquire uci_har
& $stagePython -m src.data.acquire pamap2
& $stagePython -m src.data.audit
& $stagePython -m unittest discover -s tests/data -p 'test_*.py' -v
```

- 独立环境实测 Python 3.13.7、NumPy 2.3.4、SciPy 1.16.3、Pandas 2.3.3、scikit-learn 1.7.2。四个库实际导入，`pip check` 通过。完整直接和传递依赖见 [environment.lock.txt](../artifacts/data_manifest/stage_a_audit/environment.lock.txt)，复刻已安装版本时可用该文件。现有系统 Python 包未改动。
- 两个官方原始归档均下载、保存并解压。下载器先验证已有 ZIP，完整则复用。下载走临时文件，curl 最多重试三次，CRC 检查通过后转为正式文件。外层和内层 ZIP 均检查 CRC，展开后的已有文件以大小和 CRC 核验后复用。
- 实际全量审计 **PASS**，运行约 28.2 秒。第一次执行因字段列表漏括号在语法检查处 **FAILED**，修正后重新运行并保留原日志。`artifacts/data_manifest/private/stage_a_audit/audit_attempt1_failed.log`
- 5 项阶段 A 单测 **PASS**，覆盖坏 CRC、完整归档复用和恢复被改动的解压文件、胸部列和缺失/超标统计、记录内缺失/标签/时间边界以及 DSADS 通道布局。[测试输出](../artifacts/data_manifest/stage_a_audit/tests.txt)

## 数据资源及许可

| 数据 | 保留的原始 ZIP | 实测字节数 | SHA256 | ZIP CRC |
|---|---|---:|---|---|
| UCI-HAR | `data/raw/uci_har/uci_har_240.zip` | 61,005,872 | `c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031` | 外层及内层 PASS |
| PAMAP2 | `data/raw/pamap2/pamap2_231.zip` | 688,226,940 | `76b3580bd5a804121f507717cb498c66a312ef5c774f4a78ac470e6558add352` | 外层及内层 PASS |

官方原始下载 URL、DOI、字节数、两层 SHA256 和 CRC 状态见 [UCI-HAR 清单](../artifacts/data_manifest/stage_a_audit/uci_har_archive.json)及 [PAMAP2 清单](../artifacts/data_manifest/stage_a_audit/pamap2_archive.json)。SHA256 为实测快照指纹，所查官方页面未提供可比对的 SHA256。解压根目录为各数据集目录下的 `extracted/`，其中分别是 `UCI HAR Dataset/` 和 `PAMAP2_Dataset/`。原件、内层 ZIP、发布说明均保留。

- UCI-HAR 的 UCI 目录标注 CC BY 4.0。内层 `README.txt` 要求引用 Anguita 等人，并保留禁止商业使用的旧说明。两处表述有冲突。课程科研按随包说明引用，商业使用或对外再分发前由负责人核对授权。 [UCI 数据目录](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
- PAMAP2 的 UCI 目录标注 CC BY 4.0。包内 `readme.pdf` 说明可用于学术研究并要求论文引用，未在那里声明完整的通用再分发许可。课程使用保留 Reiss 和 Stricker 的引用。 [PAMAP2 数据目录](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring)
- 依项目规则，原始数据、发布者附件、虚拟环境、处理缓存及本机详细审计表留在 Git 忽略路径。

### DSADS 作者复现资源

作者公开的 `dsads_x.npy` 和 `dsads_y.npy` 两个 Azure Blob URL 均实际发起了带 `Range: bytes=0-127` 的 GET，服务器均返回 **HTTP 409 / PublicAccessNotPermitted**。未取得作者 NPY。 [作者下载说明](https://github.com/microsoft/robustlearn/blob/main/sdmix/readme.md) · [服务器原始响应](../artifacts/data_manifest/stage_a_audit/dsads_author_get.json)

备用重建命令如下。已通过小样本通道/标签布局测试，官方 DSADS 全量下载、重建和作者训练本轮均为 **NOT RUN**。

```powershell
& $stagePython -m src.data.acquire dsads
& $stagePython -m src.data.rebuild_dsads
```

脚本以官方 19 活动 × 8 人 × 60 段的逗号分隔文件为输入，逐段验 `125×45` 和有限值。按躯干、右臂、左臂、右腿、左腿拆出五组 9 通道，生成 `data/processed/dsads_rebuilt/dsads/dsads_x.npy`（预期 `[45600,9,125]`）及 `dsads_y.npy`（预期 `[45600,3]`，零基活动、受试者、位置）。每个位置使用相同的活动和片段顺序，从而让作者加载器拼回 45 通道。传给作者加载器的 `data_dir` 是带末尾分隔符的 `data/processed/dsads_rebuilt/`。B 阶段需固定作者代码版本、核验读入及四对受试者组，并单独记录重建假设。作者原 NPY 的归一化与样本顺序无法比对，实验线写作“从官方原始数据重建”。 [DSADS 官方目录](https://archive.ics.uci.edu/dataset/256/daily) · [作者拼接逻辑](https://github.com/microsoft/robustlearn/blob/main/sdmix/datautil/actdata/cross_people.py)

## 实测数据审计

审计按发布分区/记录进行，统计层次为 UCI-HAR 的原始窗口和 PAMAP2 的时间行。两者计数单位不同。详细记录与矩阵位于 `artifacts/data_manifest/private/stage_a_audit/`，供数据审核使用。

| 项目 | UCI-HAR | PAMAP2 |
|---|---|---|
| 数据规模 | 30 人，10,299 个 128 点三轴窗口。发布者 train 21 人、7,352 窗；test 9 人、2,947 窗，受试者交集为零 | 9 人，14 个 54 列记录，共 3,850,505 行。Protocol 9 个记录、2,872,533 行；Optional 5 个记录、977,972 行 |
| 采样率 | 50 Hz，发布文档规定。文件无独立时间戳，实测每窗 128 点，与 2.56 秒一致 | 100 Hz，14 个记录的相邻时间戳步长均约 0.01 s，时间戳严格递增。作者报告原始胸部传感器有效采样率为 99.89 Hz，发布文件已同步到 100 Hz 网格 |
| 通道与位置 | 腰部 Galaxy S II 手机的 `total_acc_{x,y,z}`，单位 g，信号已滤波且含重力成分 | Colibri 胸部 IMU。胸部字段 21–37；±16g 为第 22–24 列，±6g 为第 25–27 列（均从 1 开始），两组数值单位均为 m/s² |
| 三轴方向 | 文件以手机设备轴 x、y、z 排序，论文图 1 给出手机轴向。两次试验中手机安装位置可不同，v1 窗口不含试验姿态或校准信息 | 两组三轴为设备局部坐标，发布文档可确定同组列顺序，但未给人体坐标变换，姿态四列明确无效。无法验证两套设备的人体同轴同向 |
| 非有限值 | 所有 `total_acc` 三轴有限 | 全 54 列：Protocol 3,093,966 个 NaN 单元格，Optional 952,454 个。心率因低采样率分别占 2,610,265、888,687 个。全部字段零 Inf；共同类中两组胸部各有 1,389 行至少一轴非有限（约 0.135%） |
| 幅值诊断 | x/y/z 范围分别为 [-0.467, 2.198]、[-1.588, 1.217]、[-1.640, 1.281] g。共有 525 个 x 轴读数的绝对值超过审计阈值 2 g。该阈值仅供诊断，重叠窗可能重复计数 | 全记录胸部 ±6g 组有 389 个数值超过名义 ±6g，±16g 组零超标。限制到六类，两组均零超标。±16g 六类 x/y/z 范围分别为 [-19.194, 27.522]、[-17.068, 50.871]、[-26.230, 17.128] m/s² |
| 记录与活动边界 | 9,442 对同受试者同标签相邻窗的 64 点半窗逐值一致；完整窗口精确重复组为零。独立试验边界无来源证据，`record_id=unknown` | 一文件为一受试者一发布会话。Protocol 有 190 处相邻标签变化，Optional 有 36 处。未见非递增时间、偏离 5–15 ms 的相邻步长或相邻整行重复。时间戳规则不保证传感器无丢包，且发布者说明在标签 0 段内可能拼接了中断的采集 |
| 标签覆盖 | 30 人每人六类齐全，原始标签只有 1–6，无 0 | Protocol 有 1,028,563 行共同类，929,661 行原标签 0，此外有其他非共同类。101–108 各有六类，109 六类皆空。Optional 零共同类，有 195,891 行原标签 0 |

采集与轴向依据为 UCI-HAR 包含的 `README.txt`、官方论文图 1，以及 PAMAP2 包含的 `readme.pdf`、`DataCollectionProtocol.pdf`、`DescriptionOfActivities.pdf` 和作者硬件说明。 [UCI-HAR 采集论文](https://arpi.unipi.it/retrieve/handle/11568/962678/409259/J35%20-%202013.pdf#page=6) · [PAMAP2 作者论文 §3.3.1](https://kluedo.ub.rptu.de/frontdoor/deliver/index/docId/3681/file/_PhDThesis_AttilaReiss.pdf#page=43)

### 共同标签核对

实际标签与发布版 `activity_labels.txt`、PAMAP2 随包说明 II.2 和现有唯一配置中的映射一致。PAMAP2 原始标签 0 为过渡/其他，与统一标签 0 的 walking 无关。

| 统一 ID | 中文 / English | UCI-HAR 原 ID | UCI-HAR 窗口 | PAMAP2 原 ID | PAMAP2 Protocol 原始行 | PAMAP2 可容纳整窗的计数上限 |
|---:|---|---:|---:|---:|---:|---:|
| 0 | 步行 / walking | 1 | 1,722 | 4 | 238,761 | 707 |
| 1 | 上楼 / upstairs | 2 | 1,544 | 12 | 117,216 | 446 |
| 2 | 下楼 / downstairs | 3 | 1,406 | 13 | 104,944 | 398 |
| 3 | 坐 / sitting | 4 | 1,777 | 2 | 185,188 | 710 |
| 4 | 站 / standing | 5 | 1,906 | 3 | 189,931 | 699 |
| 5 | 躺 / lying | 6 | 1,944 | 1 | 192,523 | 737 |

最后一列是连续同标签且胸部 ±16g 三轴有限片段长度除以 256 向下取整再求和，假定近 100 Hz 且无重叠。共 3,697 个候选整窗，8 位有效受试者每人六类均有候选窗。实际重采样、滤波边缘和切分后数量待实现。字段、全原始标签、文件摘要、逐列缺失和边界存于 `audit.json`。矩阵为 `uci_har_subject_activity.csv`、`pamap2_subject_activity.csv`，有限片段明细为 `pamap2_finite_runs.csv`。这些文件在上述 Git 忽略目录中，由审计命令重建。

## 推荐协议（待批准）

1. **统一物理量与传感器**。UCI-HAR 保留 `total_acc`，以 `9.80665 m/s²/g` 换算到 SI。PAMAP2 取胸部 ±16g 三列，以随包说明的推荐和双加速度计校准差异为依据。两域都保留设备局部三轴和重力，保留来源字段并记录设备坐标未知处，不按目标域统计交换、翻转或重对齐三轴。腰部与胸部的转动和振幅、两套采集滤波及动作细节有差异。例如 PAMAP2 站立可伴随说话和手势。统一单位后仍是域偏移（domain shift，两个采集条件的信号分布有差异）。
2. **首选 25 Hz × 64 点**。2.56 秒与 UCI-HAR 发布窗口一致，50→25 与 100→25 均为整数降采样。使用固定系数的抗混叠低通（anti-alias filtering，高频先被衰减，避免降采样后伪装成低频），以归一化频率设计并验证通带和 12.5 Hz 奈奎斯特频率附近的抑制。用 SciPy 多相 FIR（polyphase FIR）做候选实现。UCI 每个发布窗独立转换，预先定义窗内边缘延拓并测试端点效应。PAMAP2 按用户切分后，以文件、同一共同类、连续时间与三轴有限为边界，先断开再滤波，最后生成 64 点窗。候选步长为 64 点，若需匹配 UCI 的 50% 重叠，可预先批准 PAMAP2 步长 32。两种步长都需按用户分组，报告独立受试者数。
3. **缺失与标注规则**。PAMAP2 只纳入 Protocol 中六个原始标签，先按原顺序切段，舍弃标签 0、非共同类、含缺失点造成的断段以及不足一整窗的段尾。禁止先过滤行再拼接。待批准的时间断点条件为相邻步长落在 5–15 ms 之外，预留设备体制变化的保护。109 保留在审计表，无共同类样本，按同一规则产生零窗口。每个有效源训练折独立拟合标准化参数，源验证和最终目标均仅应用该折或对应冻结模型的源端参数。保留零方差和缺失类的显式处理。
4. **备选 50 Hz × 128 点**。保持 2.56 秒，保留 UCI 发布采样网格，只对 PAMAP2 做 2:1 抗混叠降采样。如果确认需要保留 12.5 Hz 以上成分，或 25 Hz 抗混叠滤波的短窗边缘效应过大，优先审查此方案。仍须说明 UCI 发布版已有约 20 Hz 的滤波，保留采样率并不能恢复高频或方向信息。先用合成频率、源端信号及运行开销检验，不比较目标域模型表现来决定。切换至有连续试验记录的 UCI HAPT 则属于换数据版本，须单独提案。

### 双向域泛化的数据隔离

域泛化（domain generalization）要求面向一个方向的开发只访问该方向源域。两个方向使用独立的输入清单、模型选择记录及运行目录。以下为下一步实现和验收的隔离设计。

| 方向 | 开发任务可读范围 | 最终评估输入 |
|---|---|---|
| UCI-HAR → PAMAP2 | UCI-HAR 源训练和受试者留出验证 | 封存 PAMAP2 六类记录 |
| PAMAP2 → UCI-HAR | PAMAP2 源训练和受试者留出验证 | 封存 UCI-HAR 六类窗口 |

- 数据管理员保管完整原始目录和审计明细。开发进程只暴露该方向的只读源数据根，不能挂载另一域、全库路径、完整审计或反向验证产物。实现入口校验方向、source ID、分区、根路径及缓存元数据，目标加载入口只供 G2 冻结后的独立评测进程。在当前共享工作区，Git ignore 只防提交，进程访问权限仍须在正式开发环境落实。
- 两个方向可执行同一份依据文档和数据质量先批准的通用预处理规则。各方向仅根据自身源验证做选择。共享模型、特征和搜索规则须在交换反向源验证输出前定稿。若同一人已看到反向源域分析，不得据此改另一个方向的特征、阈值、超参或早停；用独立运行记录核查。这能避免把反向实验变成目标信息旁路。
- 用户名用 `dataset:subject` 命名空间。先按用户清单切分再窗化，保留 UCI 发布窗的分区和行号。PAMAP2 保留文件和半开样本区间。候选接口为 `X=float32[N,3,T]`、`y=int64[N]`、`subject_id/domain_id/dataset_id/record_id/split`。测试应覆盖目标根不存在仍可训练、请求目标数据明确报错、验证分布变化不改变训练统计，以及跨用户/记录窗口交集为空。
- 本次由 A 执行的双库读取仅用于数据完整性审计。候选窗计数是结构可行性检查。实际切分、预处理、标准化、RF 训练及目标域评估均 **NOT RUN**。

## 下一步与 G1 状态

双库解析、资源清单、共同标签与覆盖审计已有实测证据。DSADS 作者原始 NPY 公开下载仍阻塞，备用路线可独立执行。下一步等负责人确认预处理选项，再实现并测试用户级切分、目标访问阻断、数据接口与小规模源域流程；其后才运行源域 RF 分组验证并报告各类召回、Macro-F1、Balanced Accuracy 和折间方差。接收者按最终冻结配置和提交独立复现，G1 由负责人审核。
