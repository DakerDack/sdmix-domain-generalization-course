# 阶段 A 交接记录

> **Stage A 主协议、源域数据流水线和 RF 基线均已实跑，独立 G1 复现已通过；负责人已确认批准并合并 PR #1，阶段 A 交接完成。冻结版本：`g1-data-v1`。**

接收复核与正式批准记录见 [g1_acceptance.md](g1_acceptance.md)。原始交付提交为 `603f4102afbbff96027a620f39e06bf84b74b547`；独立 [run 47315355469](https://github.com/DakerDack/sdmix-domain-generalization-course/actions/runs/47315355469) 重跑两条真实数据/RF 路径，与本交接记录的全部已发布指标一致。批准日期为 2026-12-04（Asia/Shanghai），原始实际合并提交为 `8bd68ccaa101254ac78fa23c1cb85f14ee849ed6`。这些是历史运行/批准标识；经负责人授权的邮箱隐私改写后，当前交付提交为 `857c5f59aee330616b5ad7dba0ebb38f1a7bbd90`，当前合并对应 `e3706c0001450ba139e349790b46a2488f8e13e8` 的准确映射应以 [history_rewrite_map.json](history_rewrite_map.json) 为准。
> 记录日期为 2026-12-04（Asia/Shanghai）。当前分支为 `stage-a`，审计开始时的基准提交为 `2bbee4005597d34464581b7cc8f5262484ae4dfd`。交付提交以检出后执行 `git rev-parse HEAD` 为准。候选配置 `configs/protocol.v1.json` 的 SHA256 为 `bdc3169ce38e84a3ddb17165775c2cc699e88ba5ad1dda9964200ce6dd5d1e49`。

## 执行结果与复现命令

G0 已由接收方审核。[仓库验收记录](g0_acceptance.md)保留。初始化时的个人工作站日志含本机路径，作为本地证据保存在 `artifacts/data_manifest/initialization_20261204/`。成员 A 的实现边界见[阶段 A 任务书](../tasks/stage_A.md)。

PowerShell 在项目根目录执行：

```powershell
py -3.13 -m venv .venv
$stagePython = '.\.venv\Scripts\python.exe'
git update-ref refs/replace/6879bb3d87a45fa7dcd09f6445370e4ad10965c8 711a977426ddf9ff7fe776e6d98b09100a61e99a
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

## Stage A 主协议与实际实现

负责人批准的主协议已写入 [stage_a.v1.json](../configs/data/stage_a.v1.json)，SHA256 为 `650555d8a384119706b3de640bb4d1e764369fc4d6b825afd4b8467f71168e08`。现有六类映射由 `configs/protocol.v1.json` 唯一提供。批准内容与团队冻结边界一致，原协议文件和 G0 清单均未改。50 Hz／128 点标为预声明备选，当前禁用。启用前需单独确认分析范围，目标成绩不得参与选择。

- **物理信号**。25 Hz、64 点、2.56 秒。UCI-HAR 使用 `total_acc` 三轴，乘以 `9.80665` 转为 m/s²。PAMAP2 取 Protocol 中胸部 ±16g 三轴（第 22–24 列，1 基），原单位为 m/s²。保留设备局部轴序和重力分量。腰部与胸部的位置、方向与设备响应差异仍是域偏移（domain shift）的来源。
- **抗混叠重采样（anti-alias resampling）**。先用低通衰减高频，再做整数降采样。SciPy `resample_poly` 使用固定对称 Kaiser FIR，截止参数 11.25 Hz，输入时间尺度半长度 1 秒，50/100 Hz 分别使用 101/201 抽头。边缘在各自窗口或连续段内镜像延拓。实测 9 Hz 幅度约 1，12.5 Hz 幅度低于 0.001。不同窗口独立处理可能使 UCI 发布重叠区域的两份滤波结果在端点附近略有差异。
- **UCI-HAR**。先确认发布者两个分区的用户无交集，再按原始窗口逐一转换 128→64。官方 train/test 在本方向分别用作源训练/源验证。保留发布分区和表格行号。每窗可知的滤波支持只有这一行，连续试验 ID 一律 `unknown`。
- **PAMAP2**。先按用户确定分区。从包含六类中任一原始标签的用户中，用 `default_rng(7)` 抽取两位源验证用户，其他合格用户作源训练。各文件按原始相邻顺序，在活动变化、三轴缺失、非共同类、时间步长小于 5 ms 或大于 15 ms 处断开。对同标签连续有限段分别滤波，25 Hz 网格按 64 点窗和 32 点步长取样。每个窗必须有完整 256 个原始点的名义支持。滤波支持可覆盖同段中窗外点，永远留在同一有效段内。
- **排除**。Optional 整个目录不进入流水线。原标签 0、其他非共同类、三轴非有限点、短于一窗的片段及最后一个完整窗之后的尾部均不作为样本。尾部在同一连续段中仍可参与滤波。没有插值、裁剪或按审计幅值删点。精确相同的预处理窗若出现在不同用户，会触发错误供定位。该检查对近似重复没有保证，窗口独立性主要由用户和记录分组保障。

### 实跑结果

下表类别顺序为 walking、upstairs、downstairs、sitting、standing、lying。只有当前方向的源域被各自的运行读取。所有实际产窗用户均覆盖六类。

| 源方向 | 分区 | X 形状 | 用户数 | 各类窗口数 |
|---|---|---|---:|---|
| UCI-HAR → PAMAP2 | 源训练 | `7352×3×64` | 21 | 1,226 / 1,073 / 986 / 1,286 / 1,374 / 1,407 |
| UCI-HAR → PAMAP2 | 源验证 | `2947×3×64` | 9 | 496 / 471 / 420 / 491 / 532 / 537 |
| PAMAP2 → UCI-HAR | 源训练 | `5450×3×64` | 6 | 965 / 647 / 617 / 1,133 / 1,009 / 1,079 |
| PAMAP2 → UCI-HAR | 源验证 | `1749×3×64` | 2 | 328 / 236 / 169 / 273 / 363 / 380 |

UCI-HAR 保留 10,299／10,299 个发布窗，零非有限窗排除。PAMAP2 在 9 个 Protocol 文件中生成 7,199 窗。929,661 行原标签 0、914,309 行其他非共同类、1,389 行共同类三轴非有限，各理由互斥。连续有限共同类共 959 段，其中 611 段的 39,424 行短于一窗。其余 348 段的 21,734 行落在最后一个完整窗之后。未发现超出时间步长阈值的相邻点，有 190 次相邻活动变化。一位无共同类的用户保留在原审计中，在流水线产生零窗。

### 数据接口、归一化和访问边界

`src.data.source.load_source(direction)` 返回方向独立的 `SourceData`。`partition('source_train' | 'source_validation', limit=...)` 提供 `Windows`，含 `X: float32[N,3,64]`、`y: int64[N]` 和与样本对齐的 `metadata`。元数据有 `subject_id`、`domain_id`、`dataset_id`、`record_id`、`split`、`source_partition`、`source_file`、`raw_start/raw_stop` 与 `filter_start/filter_stop`。PAMAP2 的后四列是零基的半开原始采样行区间。UCI-HAR 的这些区间指向发布窗所在的单行。`domain_id=subject_id`，ID 带数据集前缀。

`fit_normalizer()` 只从当前源训练用户的已处理窗估计各轴均值与总体标准差（population z-score）。统计量在窗与时间维汇总，重叠点按出现次数计权。某轴零方差时尺度设为 1。`apply()` 核对数据集和训练/验证角色。本次两条真实路径都验证了归一化后源训练轴均值约 0、非恒定轴标准差约 1，并读取了各自的训练、验证 `16×3×64` 有限值 batch。

代码入口按方向选定单一源根，解析路径后检查根目录边界，拒绝目标数据集、目标 split 和跨根路径。PAMAP2 反向只读取 PAMAP2 Protocol，UCI-HAR 正向只读取 UCI-HAR 发布窗口，两个进程不共用统计量或缓存。单测用只有源文件的小目录验证两条加载路径并实测越界请求被拒绝。**这是应用层约束，共享工作区仍同时拥有两库的系统读取权限。** 正式开发可由数据管理员为各方向启动独立账号或容器，只读挂载相应源根与代码，使用分开的输出卷。不要把包含原始全集的父目录、另一方向的审计明细或模型选择产物挂载给该任务。G2 配置冻结后再由独立评测入口接入目标数据。

### 运行与测试

从项目根目录用已准备的 `.venv` 执行：

```powershell
$stagePython = '.\.venv\Scripts\python.exe'
& $stagePython -m unittest discover -s tests/data -p 'test_*.py' -v
& $stagePython -m src.data.smoke uci_har_to_pamap2 --batch-size 16
& $stagePython -m src.data.smoke pamap2_to_uci_har --batch-size 16
```

隔离环境可用 `--source-root` 指向该方向只读挂载的发布目录，目录名分别为 `UCI HAR Dataset` 或 `PAMAP2_Dataset`。自定义挂载需额外记录数据管理员确认的版本。默认路径使用原获取清单中的 ZIP 指纹和已验证解压数据，smoke 不重算下载包哈希。

直接读取一个归一化 batch：

```python
from src.data.source import load_source

source = load_source('uci_har_to_pamap2')
normalizer = source.fit_normalizer()
batch = normalizer.apply(source.partition('source_validation', limit=16))
print(batch.X.shape, batch.y.shape, list(batch.metadata.columns))
```

15 项数据测试通过，覆盖频响、完整窗支持、缺失/时间/标签边界、用户重叠、重复定位与跨用户信号重复、非法标签、非有限值、UCI 记录来源、源训练统计和目标访问拒绝。真实方向日志和测试命令见 [validation.txt](../artifacts/data_manifest/stage_a_pipeline/validation.txt)。每个方向的私有 JSON、原始日志、用户×类别分布、折清单及归一化参数在 `artifacts/data_manifest/private/stage_a_pipeline/`，均不提交。运行 JSON 含基准提交、脚本和配置 SHA256、对应数据清单和耗时。

### RF 的受试者交叉验证方案

首选留一受试者交叉验证（Leave-One-Subject-Out, LOSO）。`source.loso()` 在默认源训练组内每折留一整位用户，`source.with_fold(split)` 返回该折视图，再调用 `fit_normalizer()`。实查 UCI-HAR 可生成 21 折（每折 20 训／1 验），PAMAP2 可生成 6 折（5 训／1 验），所有折均已核查六类覆盖，外层源验证用户未参与折。每折可以重新提取统计/频域特征和拟合分类器，按留出用户等权报告 Macro-F1、Balanced Accuracy、各类召回与折间方差。若用折分数选参数，外层源验证只在选定后检查一次。PAMAP2 只有六位内层训练用户，折间波动仅作描述，不能把重叠窗或共享训练用户的折当作独立观测。

## RF 基线的预检、特征与选择规则

基于数据流水线提交 `6879bb3d87a45fa7dcd09f6445370e4ad10965c8` 逐项核查源码、配置与已验收测试。流水线文件未改动。两次真实预检分别回查 UCI-HAR 的 10,299 个发布窗口标签和受试者、PAMAP2 的 7,199 个窗口的原始标签和同段滤波区间。PAMAP2 原始支持宽 256 行、步长 128 行，重叠仅发生在同一记录同一切分内。重新计算对应官方 ZIP 的 SHA256，校验 10 个 UCI-HAR 输入文件及 9 个 PAMAP2 Protocol 文件的指纹。预检也验证了目标请求被拒绝。

对 UCI-HAR 21 个和 PAMAP2 6 个内层折，以受试者成员关系独立重算合法训练行的均值、总体标准差和样本数，并与实际拟合结果逐折比较。内层验证用户及外层源验证用户均未进入内折拟合。RF 运行时也重复此检查，每折产生一个新的归一化对象，供本折的所有候选和种子使用。独立预检加上运行时检查均通过，应用层访问限制的性质见前节。

训练前固定 [RF 配置](../configs/data/stage_a_rf.v1.json)。特征只使用该窗经本折训练统计标准化后的三轴，不读取用户、活动标签、记录编号或切分标志。每轴 12 个特征，共 **36 维**：

| 组别 | 每轴特征与计算 |
|---|---|
| 时域 7 项 | 均值、总体标准差、均方根、最小值、最大值、四分位距、相邻点绝对差均值 |
| 频域 5 项 | 去均值后加 Hann 窗并作单边 FFT。排除 DC。取主峰频率、以正频率 bin 数的对数归一化的谱熵，以及 (0,3)、[3,8)、[8,12.5] Hz 的相对功率。无交流功率时五项取 0 |

每个森林固定 64 棵树、`max_features=sqrt`、`class_weight=balanced`、`n_jobs=2`。只比较 `regularized`（`max_depth=12, min_samples_leaf=4`）和 `unbounded`（`max_depth=None, min_samples_leaf=1`）。种子为 7、17、27。候选的分数先对同一留出用户的三个种子取均值，再对用户等权取均值。唯一选择指标是内层 Macro-F1，并列时取预先排在第一的 `regularized`。选定后才在完整外层训练组重新拟合归一化及每个种子的森林，并对外层源验证打分。外层整体结果汇总的是同一验证集上三次随机森林的均值，标准差表示种子波动。内层结果的方差以三种子均值后的留出用户为单位计算（样本方差，`ddof=1`）。

### 复现实验

在项目根目录、按前文准备好两个官方原包和各自的解压目录后执行：

```powershell
$stagePython = '.\.venv\Scripts\python.exe'
& $stagePython -m unittest discover -s tests/data -p 'test_*.py' -v
& $stagePython -m src.baselines.rf_audit uci_har_to_pamap2
& $stagePython -m src.baselines.rf_audit pamap2_to_uci_har
& $stagePython -m src.baselines.rf uci_har_to_pamap2
& $stagePython -m src.baselines.rf pamap2_to_uci_har
```

两次预检应先通过。若出现受试者交叉、错误标签、滤波越界或拟合统计不一致，应停止训练并排查。实际的每折训练用户、均值与尺度、候选分数、逐外层受试者各项指标、运行日志和原始输入文件指纹均保存在 `artifacts/baselines/runs/stage_a_rf_v1/`，由命令重新生成。该目录在 Git 忽略范围内。工作区里同时包含两库，数据加载限制未升级为操作系统权限隔离。

首次 RF 单测因汇总函数缺少列表闭合括号而导入失败，未执行真实拟合。修复后 20 项测试通过，失败日志保留在上述本地运行目录的 `tests_attempt1_failed.log`。真实拟合前的两次链路预检均通过。

### 实际 RF 源域结果

| 源域 | 内层 / 外层用户 | 内层 Macro-F1，regularized / unbounded | 选定候选 | 选定候选内层 Macro-F1 方差 | 外层 Accuracy | 外层 Macro-F1 | 外层 Balanced Accuracy |
|---|---:|---:|---|---:|---:|---:|---:|
| UCI-HAR | 21 / 9 | 84.56% / 84.72% | `unbounded` | 0.012897 | 85.10% ± 0.48 pp | 84.88% ± 0.51 pp | 84.74% ± 0.50 pp |
| PAMAP2 | 6 / 2 | 68.35% / 68.21% | `regularized` | 0.043646 | 71.87% ± 0.64 pp | 71.50% ± 0.79 pp | 73.08% ± 0.54 pp |

外层均值和样本标准差按三个种子计算，`pp` 为百分点。内层方差用 0–1 原始量纲。每个外层种子的混淆矩阵按真实类别为行、预测类别为列。各类 precision、recall、F1 和支持数、矩阵、种子结果及资源用量见 [UCI-HAR 汇总](../artifacts/baselines/stage_a_rf_v1/uci_har_to_pamap2.json)和 [PAMAP2 汇总](../artifacts/baselines/stage_a_rf_v1/pamap2_to_uci_har.json)。依据两个汇总附带的六类顺序，三种子平均召回分别为：

| 源域 | walking | upstairs | downstairs | sitting | standing | lying |
|---|---:|---:|---:|---:|---:|---:|
| UCI-HAR | 90.79% | 84.71% | 75.71% | 80.18% | 77.07% | 100.00% |
| PAMAP2 | 51.93% | 84.89% | 87.77% | 60.93% | 57.02% | 95.96% |

逐受试者表现保留在本地两个方向的 `results.json`，含每个种子的三项指标、类别报告和混淆矩阵。逐受试者先对种子平均后，外层 Macro-F1 的范围为 UCI-HAR 65.05%–94.97%、PAMAP2 65.11%–73.79%。独立用混淆矩阵重算了所有整体、逐类和逐受试者指标，按受试者相加与整体矩阵一致。 [验证日志](../artifacts/baselines/stage_a_rf_v1/verification.txt)

| 源域 | 整条 RF 命令耗时 | 外层每种子拟合平均 | 预热后批量预测折算每窗 | 内存序列化模型大小 |
|---|---:|---:|---:|---:|
| UCI-HAR | 105.74 s | 0.85 s | 5.63 μs | 4.23 MiB |
| PAMAP2 | 35.50 s | 0.51 s | 7.36 μs | 2.70 MiB |

量测使用 Windows、Python 3.13.7、scikit-learn 1.7.2，机器可见 28 个逻辑 CPU，RF 使用 2 个工作线程。整条命令耗时含数据加载、内层搜索和外层评估，预测折算值为每个种子五次完整验证批次预测耗时中位数除以窗数，再对种子平均，不含特征提取或加载。这是批量吞吐折算，单窗在线延迟需另测。模型只在内存中测量序列化大小，未落盘。

两个候选内层 Macro-F1 的差距都不足 0.2 个百分点，远小于折间波动。内层选中候选的 CV 分数可能有选择偏差，外层验证提供独立的源域复核。尤其 PAMAP2 外层只有两位用户、内层只有六位用户，种子标准差不能代表总体受试者不确定性。两域的观测指标均是各自源域内的跨用户结果。跨数据集目标评估、50 Hz 敏感性实验和 SDMix 复现均为 **NOT RUN**。

## G1 验收清单

| G1 项目 | 交接证据与状态 |
|---|---|
| 两库解析、字段、单位、样本量 | 实际数据审计和正式产窗记录齐全 |
| 共同标签与受试者×类别覆盖 | 六类标签映射核对通过，原始与产窗矩阵保存在原数据审计和流水线本地证据目录 |
| 数据接口和可追溯元数据 | 已用两个真实方向验证训练和验证最小 batch，UCI-HAR 连续记录保持 `unknown` |
| 用户分组、窗口边界与统计拟合防泄漏 | 20 项自动化测试、两次真实预检、27 个内折的训练统计比对和 RF 运行证据通过 |
| RF 真实源域指标与 CV 方差 | 两个方向都已完成，汇总及可复现命令见上文 |
| DSADS 作者文件与备选路线 | 作者 NPY 公开地址的 Range GET 实测 HTTP 409，官方原包重建脚本及小样本测试已记录。全量 DSADS 重建仍为 **NOT RUN** |
| 提交、版本、命令、日志和限制 | 基准及配置哈希记录在汇总，交付提交以 `stage-a` 检出的 `git rev-parse HEAD` 为准 |

**G1 建议：提交负责人验收。** 请按交付 SHA 独立核对配置和数据版本，复现最小源域路径并记录接收意见。负责人正式批准后才进入阶段 B。
