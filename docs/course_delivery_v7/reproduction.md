# 第 07 题统一复现指南

提交包当前核验入口见[提交源码说明](../../提交源码说明.md)。一键核对使用 `python -X utf8 -B delivery/verify_submission.py`；它同时覆盖最后的 20/50 轮配对实验。下文报告表号为团队共享审阅稿编号，个人报告按表题定位。

## 先用提交包核对数字

解压本人候选包，进入“项目源码”。用 Python 3.12 或 3.13 正常模式执行。只需要标准库，无需账号、Git、原始数据或模型。建议在干净的解压目录执行，框架检查会遍历目录内所有 Markdown 链接。

```bash
python --version
python -B scripts/verify_delivery.py
```

命令依次核对项目结构和链接、论文 216 个单元各 3 种子及 378 条图级记录、三项论文结果测试、FS1、TC1、G3 归档和 60 份混淆矩阵。G0 自带的 NOT RUN 提示只描述它自身的检查范围。任一检查失败即停，先查解释器、解压完整性和文件哈希，不调整数值或容差。

|问题|结果与对应入口|
|---|---|
|作者方法和原文有多接近|[主表逐格矩阵](../../artifacts/course_final/matrix.csv)按 table、data、target、method、seed 查找。acc 是比例，paper_pct 与 delta_pp 分别为百分数和百分点。图 5–10 见[逐图记录](../../artifacts/course_final/figures.csv)。报告表 35–37 是完整预算，前面的百步结果只说明早期筛查|
|纯源训练能否迁移|[G3 主表](../../artifacts/results/summary/table_main.csv)、[类别](../../artifacts/results/summary/table_per_class.csv)、[资源](../../artifacts/results/summary/table_resources.csv)。报告表 17–18、PPT 8–10。正式口径使用目标库全体人|
|只调分类层是否有用|[FS1 表 42–43](fewshot_results.md)和 [FS1 明细](../../artifacts/fewshot_v1/summary.csv)。每类 0/1/5 窗，三档对同一批人计分|
|用未标注的新设备数据做对齐如何|[TC1 表 44–45](target_coral_results.md)和 [TC1 明细](../../artifacts/target_coral_v1/summary.csv)。每个编码器配两个重新拟合的分类器，种子逐一配对。只在这两个条件内部算差。正式 PPT 第 12 页分别说明 FS1 和 TC1|

若从 GitHub 获取，[交付分支](https://github.com/DakerDack/sdmix-domain-generalization-course/tree/codex/course-delivery-v7)须保留完整历史。已经有提交包可跳过导出。下列命令从新目录开始，不覆盖已有成果。

```bash
git clone --branch codex/course-delivery-v7 --single-branch https://github.com/DakerDack/sdmix-domain-generalization-course.git SDMix-review
cd SDMix-review
git rev-parse HEAD
python -B reports/handoff/export_replay_v2.py
# 导出目录按实际 Commit 命名；此处仍在 Git 克隆根目录复核
python -B scripts/verify_delivery.py
```

历史源码清单分三层：7a8ac1f 对应“课程源码校验.sha256”，后续为 FS1.sha256、TC1.sha256。本提交包的最终完整清单为 SOURCE.sha256，导出提交见 SOURCE_COMMIT.txt，科学基线与说明增量见提交源码说明。Git 克隆导出器仅导出对应已提交快照，使用命令输出的实际目录名。使用本指南优先于原包“先读我”中的早期复核步骤。训练需要 Git 元数据、外部数据及独立实验目录。以下是重建操作说明，日常核查到此即可。

## 版本与环境

|批次|运行平台及资源|解释器与关键依赖|证据|
|---|---|---|---|
|G3 首轮|Ubuntu 24.04，AMD EPYC 9V45 训练、Intel Xeon 6975P-C 计分，CPU 2 线程。历史 RAM 容量与峰值未记录|Python 3.13.7，PyTorch 2.8.0+cpu，NumPy 2.3.4，SciPy 1.16.3，pandas 2.3.3，scikit-learn 1.7.2|[首轮 47784913469](https://github.com/DakerDack/sdmix-domain-generalization-course/actions/runs/47784913469)，[评测交接](../handoff_C.md)|
|云端 USC68 的 192 个 CNN|Cloud Studio Linux x86_64，64 核 128 GB 档，日志一度显示 124,292 MiB 可用|Python 3.13.3，PyTorch 2.8.0+cpu，NumPy 2.3.4，SciPy 1.16.3|[CPU 日志](../../artifacts/usc68/usc68.log.txt)|
|云端 USC68 的 12 个 GILE|Linux，NVIDIA A10，资源页 20 核、116 GB 主存、24 GB 显存，2 路并行。CPU 中断结果没有混入|Python 3.11.1，PyTorch 2.10.0+cu128，CUDA 12.8，NumPy 2.3.5|[GPU 日志](../../artifacts/usc68/a10.log.txt)及[设备切换](../course_fill/usc68_a10.md)|
|本机 FS1、TC1|Windows 11 10.0.22631，i9-13980HX，24 核 32 线程，16 GiB 安装内存。仅用 CPU，PyTorch 两线程，TC1 的 BLAS 单线程|Python 3.13.3，PyTorch 2.8.0+cpu，科学计算库与 G3 相同|本机 Win32_Processor、Win32_PhysicalMemory 和系统版本核查，[FS1 日志](../../artifacts/fewshot_v1/source.jsonl)、[TC1 清单](../../artifacts/target_coral_v1/lock.json)|

云端主存和显存是当时资源页规格。日志中的空闲量、平台规格与进程峰值是三个不同量。历史设备未记录项不能用当前机器代填。分类参数量、实际适配耗时和计时起止见上表所链结果。不同平台的执行速度及种子波动分别解释。

## 获取数据和恢复环境

Windows 下运行下列合成单元测试前先设置 `$env:PYTHONUTF8='1'` 与 `$env:PYTHONIOENCODING='utf-8'`，使父子进程使用一致编码。G0 Git 测试和训练 provenance 需要真正的 Git 工作区。50 轮历史源码的两个换行差异可由本包 `delivery/prepare_replay_snapshot.py` 在新副本按原指纹恢复，详见提交说明；恢复工具本身不训练，也不补装外部资源。

按来源页面的当前条款及原始包说明使用。历史文件指纹用于发现版本差异，不得为了匹配数量删掉不利样本。

|来源|本项目用途及获取证据|
|---|---|
|[UCI-HAR 240](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) 与 [PAMAP2 231](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring)|UCI 目录列 CC BY 4.0，按原作者要求署名。校验 [手机归档](../../artifacts/data_manifest/stage_a_audit/uci_har_archive.json)、[胸前归档](../../artifacts/data_manifest/stage_a_audit/pamap2_archive.json) 的外层、内层 ZIP 及 CRC。保留官方预窗，PAMAP2 按活动边界和连续记录分段|
|[DSADS 256](https://archive.ics.uci.edu/dataset/256/daily+and+sports+activities)|UCI 目录列 CC BY 4.0。取原始 19 类、8 人、60 段的九轴五位置数据。[原始哈希与缓存审计](../../artifacts/paper_full_v2/audit.json)|
|[UniMiB SHAR](https://github.com/Hangwei12358/cross-person-HAR)|按研究归档说明取得 acc_data.mat、acc_labels.mat 及原 readme，核对样本和用户。再分发权限未确认，不随包分发|
|[USC-HAD](https://sipi.usc.edu/had/)|按研究使用条件取得数据，[版本和分组](../course_fill/usc68.md)及[缓存清单](../../artifacts/usc68/plan.json)。已专用于论文重建，不再预留盲测|

以下命令只用于获准的独立重建。使用全新 Git 副本和独立虚拟环境。示例在仓库根目录执行。Windows 可用 py -3.13 创建环境并在 PowerShell 激活。Python 3.13.3 用于本机补充，G3 采用表中的历史环境。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python -m pip install -r configs/models/requirements-b.txt
python -m pip check
python -B -m unittest discover -s tests/analysis -p test_target_coral.py -v
```

在源训练副本中按方向只取得相应源库。示例为手机方向，胸前方向将 uci_har 换为 pamap2 并交换方向。下载使用 curl，按工作流重定向清单，保留归档原件。核对 SHA256 后再处理。

```bash
python -c "from pathlib import Path; from src.data import acquire as a; a.OUTPUT=Path('.tools/acquisition'); a.acquire('uci_har')"
python -m src.data.smoke uci_har_to_pamap2
python -m src.training.run uci_har_to_pamap2 --config configs/experiments/stage_b_final.v2.approved.json --output artifacts/results/checkpoints/g2_v1
```

手机总加速度和胸前 ±16g 三轴统一为 m/s²，25 Hz、64 点、六类。详见[数据协议](../02_data_protocol.md)与[实现配置](../../configs/data/stage_a.v1.json)。G3 每方向 9 法 × 3 种子，Adam、20 轮，按源验证宏 F1 首次最高点保存。源端独立完成后才将 54 个检查点交给评测副本。G3 首次结果受保护，不对原目录再次计分。评测副本按[完整工作流](../../.github/workflows/stage-c-formal.yml)依次执行 export_target、integrity、evaluate_cnn_targets、evaluate_rf_targets 和 statistics，指纹不匹配先停。RF 历史 Git 别名与依赖另见[迁移说明](../privacy_rewrite.md)。输出为新副本的 artifacts/results/raw 和 summary。

## 论文线和扩展线

- [论文](https://arxiv.org/abs/2206.06629)、[微软实现 a9a986f](https://github.com/microsoft/robustlearn/tree/a9a986f1720569015cff7a48d7f59fe22675e142/sdmix)与[作者差异](../course_sprint/author_parity.md)。`python -m src.training.author_check --rebuild-and-run` 的默认 3 步仅作接口验证。36 次完整对照见[历史结果](../performance_recovery/results_S1.md)。作者预处理数组请求返回 409，原始索引、分组、部分超参数均无法完全核实。V6 A 存在训练与验证共享帧，仅作诊断，未填入正式主表。
- 重建论文前检查[分组及参数](../course_fill/audit.md)、[原始代码来源](../../original/README.md)与对应历史版本。V3 依赖原始缓存与上游实现，入口 `python -m src.replay_v3 prepare`，再用 `python scripts/check_replay_v3.py`，按[原预算与执行顺序](../paper_reproduction/replay_v3_results.md)分块。V1 的 100 步只作历史对比。V7 的源验证跟踪见[复核流程](../paper_reproduction/replay_v7_replay.md)。
- 补全阶段的初始版本和允许队列见[固定配置](../../configs/course_fill.json)。在具备历史缓存、jobs.csv 且无旧输出的工作区，先 `python -m src.course_fill first`，再按队列运行，如 `python -m src.course_fill shar 1`。单个队列锁定后才允许 `python scripts/score_course_fill.py shar`。GILE 使用[独立 100 轮方案](../course_fill/gile.md)，入口 `python scripts/run_course_gile.py shar person pam`。三种子为 7、17、27，主 CNN 使用 150 轮等价预算。
- USC68 依赖[准备与校验](../../artifacts/usc68/verification.md)中指定的历史版本、外部数据和专用 Linux 工作区。依次使用 scripts/prepare_usc68.py、test_usc68.py、pack_usc68.py，原 192 项 CPU 与 12 项 A10 的执行分别见[初始方案](../course_fill/usc68.md)和[切换记录](../course_fill/usc68_a10.md)。不要按初版中断点重复计入结果。图 8d/e 的 24 个语义组件补充另从 884b350 的旧索引起步，依次运行 `python scripts/semantic8_train.py plan`、`python scripts/semantic8_train.py pilot`、`python scripts/semantic8_train.py rest --workers 6`，全组锁定再评，详见[补充记录](../course_fill/semantic8_results.md)。
- 所有训练入口有已有记录拒绝、版本或外部依赖检查。提交包不含上游私有缓存、原始库、训练权重和 Git 历史，仅凭压缩包可完成离线复算。历史训练步骤没有在本次交付时重新启动。

## FS1 与 TC1 的安全顺序

在新副本中完成两库获取。FS1 训练各自只读取相应源库。下列命令中的 INPUT_SHA、HEAD_SHA、FS1_SHA 须替换为当前新运行在上一步实际打印的值。先记录清单，再运行对应计分命令。不能通过去掉校验使用不匹配的权重。

```bash
python -m analysis.fewshot uci_har_to_pamap2
python -m analysis.fewshot pamap2_to_uci_har
python -m analysis.fewshot prepare
python -m analysis.fewshot fit
python -m analysis.fewshot evaluate --lock FS1_SHA
python -m analysis.target_coral prepare
python -m analysis.target_coral fit --seal INPUT_SHA
python -m analysis.target_coral evaluate --seal HEAD_SHA
```

FS1 源模型取源验证宏 F1 首次最高，固定 20 轮。监督微调仅改末层 390 个参数，Adam 20 步，学习率 0.001，权重衰减 0.0005。TC1 可跳过 FS1 的监督拟合与评分，只需原 24 份源权重、源日志及相同计分包。TC1 的准备步骤核对分组和历史计分包，生成无标签 X 与用户码。严格复核绑定历史二进制指纹，若新机器生成的检查点或计分包不同就停止，另存差异。未经核实不能把另一批数据写入 TC1。核验命令无须重建这些文件。

TC1 使用源验证选出的 64 维编码器、单位阵正则化、同规格的 L2 多类逻辑回归。源线性对照只用源均值，对齐组用全部独立适配人的无标签窗。原数据已有活动边界，计分人和适配人无交集。拟合记录为 .tools/target_coral_v1/lock.json，48 个局部分类器在 heads，逐人记录在 scores。每个实验单独保留失败、签名及日志。不得在当前交付副本运行会重新评分的步骤。

## 文献与正文对应

报告文献 [1–9] 对应原论文、微软快照、五个数据库、Mixup 和项目。表 36 的多方法比较和附录指标分别对应以下原始资料。

- [10] [经典 CORAL](https://arxiv.org/abs/1511.05547)用于 TC1 的协方差变换。[11] [Deep CORAL](https://arxiv.org/abs/1607.01719)用于说明训练中的协方差惩罚，G3 改为源用户间对齐。
- [12] [DANN](https://jmlr.org/papers/v17/15-239.html)的域对抗机制与 [13] [GroupDRO](https://arxiv.org/abs/1911.08731)的最坏组风险分别说明两种不同的域处理方式。
- [14] [RSC](https://arxiv.org/abs/2007.02454)、[15] [ANDMask](https://arxiv.org/abs/2009.00329)、[16] [GILE](https://cdn.aaai.org/ojs/17416/17416-13-20910-1-2-20210518.pdf)为论文对照来源。算法设置和改动按本项目日志核查。
- [17] [校准研究](https://proceedings.mlr.press/v70/guo17a.html)对应表 43、45 的置信度校准误差。本项目用最大预测概率分 15 个等宽箱，按箱内样本占比加权。
