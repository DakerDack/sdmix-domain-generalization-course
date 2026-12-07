# 阶段 B 交接记录（G2 待审核）

> 原八方法接收版本 `ae752e0` 已由负责人审核、成员 B 独立接收并确认；后续 [追加决定](https://github.com/DakerDack/sdmix-domain-generalization-course/pull/2#issuecomment-7435733074) 要求在目标解封前补第九个 source-only CORAL。本文件保留八方法历史证据，新增实现、v2 配置和增量审核见 [handoff_B_coral.md](handoff_B_coral.md)。原签收不自动覆盖新增方法；尚未合并、打标签或批准真实目标评测。

执行者：项目负责人；接收者：成员 B。阶段顺序仍为 G0→A→G1→B→G2→C→G3→报告/PPT→G4。负责人已授权开始 B；本交付不代表 G2 已由负责人和接收者验收，**阶段 C 与真实目标评测均未启动**。

审核入口：[PR #2](https://github.com/DakerDack/sdmix-domain-generalization-course/pull/2)。数学、偏差及限制见 [method_spec.md](method_spec.md)。G1 数据、代码、配置、RF 结果均未修改。[正式配置](../configs/experiments/stage_b_final.v1.json) 固定所有训练参数、实现文件 SHA256、种子、指标、资源量测和最终目标输入契约；配置的 `gate` 保持 `G2_REVIEW_PENDING`。最终接收时用 PR 头提交的 `git rev-parse HEAD` 作为检出点，不将运行记录的合成 merge SHA 误当作里程碑标签。G2 通过后才由负责人合并并创建 `g2-method-v1`。

## 已完成和证据

首次真实源域预实验：[run 47327754765](https://github.com/DakerDack/sdmix-domain-generalization-course/actions/runs/47327754765)，分支头 `70a212caea833ef31890c4eeb329771c1ddd3385`。运行中使用的 checkout SHA、逐文件代码指纹、环境、源训练归一化、每轮源验证、逐用户混淆矩阵、资源和权重 SHA256 均在每个结果 JSON 中。永久小型证据位于 [run_47327754765](../artifacts/pilot/stage_b_v1/run_47327754765/provenance.json)，另有逐文件校验清单。原始数据和权重未上传公开仓库。

11 项算法/整合测试执行了 10 项，通过；CUDA 一致性一项因无 GPU 明确 SKIP。首轮受测模型/算法/训练模块覆盖率 89%。G1 的 20 项测试再次通过。新增冻结推理接口只用合成数组测试，最终提交的补充 CI 证据见本文件末尾验收记录，不能以首轮证据替代后续变更验证。

| 方法 | UCI-HAR 源验证 Macro-F1 | PAMAP2 源验证 Macro-F1 |
|---|---:|---:|
| ERM | 89.9522% | 74.5355% |
| Mixup | 91.3131% | 75.0864% |
| 语义 Mixup（CE） | 89.9105% | 73.7975% |
| margin-only Mixup | 89.1681% | 76.4872% |
| SDMix | 90.0478% | 73.8960% |
| SDMix-A | 89.0745% | 76.9745% |
| SDMix-B | 89.2205% | 75.9558% |
| SDMix-A+B | 89.8545% | 75.2983% |

所有数值均是种子 7、5 epoch 内按源验证 Macro-F1 选出的 checkpoint，**不是正式目标成绩，也没有三种子误差条**。按预声明的扩展候选规则，UCI-HAR 源任务推荐 A+B，PAMAP2 源任务推荐 A；所有消融仍保留正式评测，不能省略低分结果。UCI-HAR 上所有扩展低于 SDMix，且 SDMix 低于普通 Mixup。PAMAP2 的 A 优势也不能外推为目标域收益或统计显著性。

DSADS 作者线已固定官方 commit `a9a986f1720569015cff7a48d7f59fe22675e142`。原始 NPY 地址实测 HTTP 409；官方 UCI 原包成功下载与重建，原包 SHA256 为 `f42ad7744ecf14151c9fa3a86dfb5b24de9d7cb7ffe956ef5de242983459c77e`。作者 `.cuda()` 的无参数调用在独立副本中替换为 `.cpu()`，不改 loss 或模型。未修改作者 loss 与课程 loss 的 16 个样本数值及分类器梯度最大差均为 0。重建输入 `[45,1,125]`，训练组为零基用户 [2,3]、[4,5]、[6,7]，各 2280 窗；留出 [0,1] 未评测。实际执行 3 次参数更新，loss 为 0.845376、1.429680、−2.378258，半径有限且正。这是最小真实训练核验；**完整论文准确率复现 NOT RUN**，原作者 NPY 的归一化与顺序仍 UNKNOWN。原始/重建数组 SHA256、源码指纹和 CPU 兼容改动计数见 [作者记录](../artifacts/pilot/stage_b_v1/run_47327754765/author/result.json)。

## 环境与最小复现

参考环境：独立 GitHub Actions Ubuntu 24.04、Python 3.13.7、PyTorch 2.8.0+cpu、G1 固定 NumPy/SciPy/Pandas/scikit-learn；完整传递依赖见 [环境锁](../artifacts/pilot/stage_b_v1/run_47327754765/uci/environment.lock.txt)。各源方向在独立干净 runner 中只获取自己的源库，另一数据集未下载；DSADS 单独 job。未在本机声称 PyTorch 环境准备成功：本机 Windows wheel 下载在 35.4/241.3 MB 超时，执行验证改在云端完成，系统和 G1 环境未改。

在 Python 3.13.7 隔离环境中，从仓库根目录执行：

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python -m pip install --index-url https://pypi.org/simple -r configs/models/requirements-b.txt
python -m pip check
python -m unittest discover -s tests/algorithms -p 'test_*.py' -v
python -m unittest discover -s tests/data -p 'test_*.py' -v
python scripts/validate_scaffold.py
```

新克隆复跑 RF 时仍按 [G1 交接](handoff_A.md) 使用已文档化的历史 SHA 兼容命令。B 的新训练入口不依赖该历史 SHA。G1 的真实 RF 独立复现已在本会话验收完成，本轮复用指纹和既有独立日志，并重跑数据单测，不再重复搜索 RF 参数。

单方向、单方法真实最小路径（仅需 UCI-HAR）：

```bash
python -m src.data.acquire uci_har
python -m src.training.run uci_har_to_pamap2 --method sdmix_ab
```

完整源预实验将上一命令去掉 `--method`，另一方向在独立环境先 `python -m src.data.acquire pamap2` 再运行 `python -m src.training.run pamap2_to_uci_har`。重复运行须显式换一个 `--output` 目录；已有实验不覆盖。默认输出为 `artifacts/pilot/runs/stage_b_v1/<direction>/<method>/<seed>/`，含 `history.json`、`result.json`、`best.pt`，均被 Git 忽略。路径参数 `--source-root` 仅接收该方向的源发布目录；自定义数据不绑定官方原包指纹，需要管理员另行确认版本。新入口会对默认官方 ZIP 重算 SHA256，与 G1 记录一致后训练。

独立作者核验（不替代课程模型训练）：

```bash
python -m src.training.author_check --rebuild-and-run
```

第三方源码和 CPU 兼容副本留在忽略的 `original/` 下，原始快照不改动。作者训练和官方下载需要网络；已有完整原包会复用，重建目录会保留。

## G2 后由成员 B 执行的冻结协议

必须先由负责人审核 G2，再由成员 B 在新工作树独立复现上述最小路径、记录接收意见。以下是阶段 C 的交付接口，**本轮未对真实目标执行**。

正式配置对两个方向、八个方法统一 20 epoch，种子固定 7/17/27，不再搜索超参。训练集是 G1 原划分；每轮只在相应源验证集选择最佳 Macro-F1 checkpoint，并列取最早轮。不要将全部源验证用户合并回训练集。正式目标打开之后不重新选择扩展、预算、checkpoint 或超参。

```bash
python -m src.training.run uci_har_to_pamap2 --config configs/experiments/stage_b_final.v1.json --output artifacts/results/checkpoints/g2_v1
```

反向在只具 PAMAP2 源数据的环境将 direction 换为 `pamap2_to_uci_har`。源模型权重和归一化统计需由执行成员在仓外保留；CI 仅归档日志，不分发模型。

目标管理员在 G2 后依据 G1 冻结预处理准备 NPZ，字段为：未标准化的物理量 `X: float32[N,3,64]`、`y: int64[N]`、`subject_id: unicode[N]`、`dataset_id: unicode scalar`。UCI-HAR 目标使用全部 30 人、10299 个合法窗；PAMAP2 目标使用全部 8 个有效用户、7199 个合法窗。对目标不拟合标准化、不按标签重采样、不改变窗口或排除规则。管理员可在独立最终评测进程中用另一方向的 `SourceData.windows` 导出同一 G1 物理量，不调用其 `fit_normalizer()`；目标清单和输入文件哈希另存。C 阶段的导出与统计脚本由成员 B 负责，不在阶段 B 提前执行。

```bash
python -m src.training.predict --checkpoint artifacts/results/checkpoints/g2_v1/uci_har_to_pamap2/sdmix/7/best.pt --target-bundle data/processed/final/pamap2.npz --freeze configs/experiments/stage_b_final.v1.json --output artifacts/results/raw/uci_har_to_pamap2_sdmix_7.json
```

该入口先分别核对配置 `status=FROZEN` 与正式批准 `gate=G2_APPROVED`，再核对模型配置/种子/方向/代码哈希/目标结构，使用 checkpoint 中的源训练均值和尺度，输出整体、每类、每受试者指标和混淆矩阵，不调参、不选模型。当前 `G2_REVIEW_PENDING` 必须在读取 checkpoint/目标文件前被拒绝，以上命令在负责人未来正式批准之前不能执行目标评测。NPZ 的生成及真实目标结果仍为 NOT RUN。正式统计按种子均值±样本标准差；受试者层面的配对 bootstrap 10000 次、seed=20261204、95% percentile CI，不把重叠窗或随机种子当独立受试者。预定主要比较为 SDMix−Mixup、选定扩展−SDMix；保存全部方法和消融。

资源至少保留训练/每轮耗时、26118 参数、批量推理折算每窗耗时、权重字节、设备和线程；GPU 峰值仅在有 GPU 时量测。首轮两线程 CPU 每轮约 0.21–1.18 s，正式预算据此固定，不能跨不同机器直接解释效率比值。

## 已知限制与失败项

- 原作者 NPY 无法获得；DSADS 只完成官方原包重建的有限步训练，不能报告完整论文准确率。
- GPU 一致性未运行；当前冻结参考为 CPU。若改为 CUDA，应先独立跑一致性测试、记录依赖并经协议变更流程确认，不能默默替换正式环境。
- 单种子短源预实验不证明创新有效；源验证多轮选择也有选择偏差，保留全部历史。
- 本地依赖安装超时；初始缺依赖测试 FAILED，普通沙箱下临时目录权限导致 G1 测试 FAILED；正常权限下 20 项 G1 测试通过，云端算法验证通过。这些不是隐藏的成功实验。
- 第三方快照最初漏 README 图片，已从固定官方 commit 补齐忽略目录的资源，本地 G0 链接检查重新通过；已验收 G1 科学代码未动。
- G2 正式批准、成员 B 独立接收、三种子正式实验、真实目标推理、统计制图均未完成。不得将交接文档的未来命令写成已运行结果。

## 最终验证记录

最终科学实现检出点为 `23c1bf5b035e64cf0fc96802eaa6ec310ce0eb36`。[最终 G2 CI run 47329699017](https://github.com/DakerDack/sdmix-domain-generalization-course/actions/runs/47329699017) 的两个源任务及 DSADS 任务全部 success；[G0 run 47329698996](https://github.com/DakerDack/sdmix-domain-generalization-course/actions/runs/47329698996) 通过。算法/整合/冻结配置/合成推理共 12 项测试：11 通过、1 项 CUDA SKIP；纳入推理模块后覆盖率为 83%（321 行中 268 行覆盖）。G1 20 项测试及本地 G0 四组测试通过。G1 科学代码、配置、既有数据/结果归档与 `g1-data-v1` 逐文件保持不变。

审核修复前的正式配置原始文件 SHA256：`22806c6bdfdb85c34eb97bcae3786b0cbe0a04a5b3814c495432ea0f127b23c5`，其字节原件保留在 [release_before_fix.json](../artifacts/pilot/g2_review_fix/release_before_fix.json)。源预实验配置原始文件 SHA256：`54abd58ec057716a96c3846883ec09b6d48560769b960c2115ddc113824d78df`。结果 JSON 的 `config_sha256` 则是排序 JSON 的规范化摘要，两者用途不同。上述历史运行的日志、三份下载包指纹、实际 checkout SHA、各方法源数据重算指纹与复测对比保留在 [原技术验证摘要](../artifacts/pilot/stage_b_v1/final_verification/summary.json)，同目录有逐文件校验清单；本轮修复后的记录见下节，不能将历史通过状态作为新代码的验证。

独立重跑的 PAMAP2 八个方法三项指标均与首轮一致；UCI-HAR 的最大 Macro-F1 差为 0.0170853（1.7085 个百分点，出现在 SDMix），部分其他方法也有变化。训练配置、直接依赖版本、源训练归一化统计相同，原算法/骨干实现未改；尚未定位跨 runner 数值分歧的根因，不声称逐值可复现。两次结果均保留，扩展选择仍依据预声明的首次源预实验，未因重跑重新挑选。正式方法比较须在每个方向的同一参考机器上运行全部方法/种子，保留 CPU 型号与 PyTorch 后端信息，报告三种子方差；不能把单种子分差解释为稳定增益。完整论文成绩、GPU 一致性与实际目标评测仍未运行。

**技术材料已完成，G2 正式批准和成员 B 独立接收仍为 PENDING。** 本轮没有代替成员 B 签收，没有合并 PR #2 或创建 G2 标签，没有进入阶段 C。

## PR #2 G2 审核收尾（2026-12-04）

审核依据：[技术审核评论 7411089977](https://github.com/DakerDack/sdmix-domain-generalization-course/pull/2#issuecomment-7411089977)。唯一 P0 是预测入口把配置冻结误当正式批准；修复在函数最前面独立核对 `status` 与 `gate`，只有 `FROZEN` + `G2_APPROVED` 才能继续。待审核、缺失、未知及拒绝状态均抛出 `PermissionError`，在任何 checkpoint/目标读取之前停止；无绕过开关。源域训练路径不受批准门禁影响。当前仓库仍为 `FROZEN` / `G2_REVIEW_PENDING`，未自行授予批准。未来批准由负责人单独留审查依据并提交状态变更，不得仅为运行命令而改成已批准。

正式配置仅改 `code` 内 `src/training/predict.py` 的绑定 SHA256，新的配置文件 SHA256 为 `c1edfc43a053a53f30e4ac590dc7e056e9f97e0d749998265fb18cb08a1aa1dc`，预测代码 SHA256 为 `5fc85768fba9b1562635a2a4ecfb7d04c7375feb78d2e72cae99075d0110de76`。`test_review_fix_changes_only_predict_code_binding_and_keeps_pending` 将当前配置与旧原件逐字段比较，保证训练配置、统计、种子、候选方法/选择结果和资源方案不变。G1 冻结协议和既有实验/失败记录均保持原样，未重新选择方法、调参或进行真实目标测试。

先提交回归测试 `f626b62a197616e8623e099f6a36ac62283be774`，在 [run 47332644844](https://github.com/DakerDack/sdmix-domain-generalization-course/actions/runs/47332644844) 两个独立 CPU job 中均复现预期失败（17 测试，拒绝门禁的 7 个子情况 ERROR、CUDA SKIP 1），失败日志永久保留为 [red_tests_47332644844.txt](../artifacts/pilot/g2_review_fix/red_tests_47332644844.txt)，不是隐藏的失败。修复后新增测试还检查：批准不能代替配置冻结，批准不能绕过源域选择契约和代码哈希，命令行用当前待审核配置被拒且不生成结果，获批合成配置可走通既有整合路径。测试中的批准仅为内存对象，实际目标文件读取次数为零。

本地 G0 框架检查、4 组 G0 单测和 20 项 G1 数据测试已重跑通过，日志存于 [local_scaffold.txt](../artifacts/pilot/g2_review_fix/local_scaffold.txt)、[local_g0_tests.txt](../artifacts/pilot/g2_review_fix/local_g0_tests.txt)、[local_g1_tests.txt](../artifacts/pilot/g2_review_fix/local_g1_tests.txt)。本机 PyTorch 安装仍未成功，算法与评测门禁的真实依赖验证使用原已声明的干净云端 CPU 环境。

修复实现提交 `e3f8e7d9c85cd07695f0442ec71848c5509ec1c6` 的 [G2 回归 run 47333565721](https://github.com/DakerDack/sdmix-domain-generalization-course/actions/runs/47333565721) 三个 job 全部 success；[G0 run 47333565809](https://github.com/DakerDack/sdmix-domain-generalization-course/actions/runs/47333565809) success。两个独立 CPU runner 均验证：19 项算法/训练/门禁测试，18 PASS、1 CUDA SKIP；其中 7 项批准门禁测试全部 PASS，包含命令行拒绝和仅合成数据的获批路径；20 项 G1 数据测试全部 PASS；覆盖率 85%（323 行中 273 行覆盖）。CI 按未修改的预实验配置重跑两个源任务共 16 组，并重跑作者有界 DSADS 核验，均通过，未依据新分数重选方法或修改参数。源验证分数的重跑不构成真实目标评测。

本轮 [verification.json](../artifacts/pilot/g2_review_fix/verification.json) 保存红/绿提交和运行号、归档 SHA256、状态、限制和新/旧配置摘要；[证据校验清单](../artifacts/pilot/g2_review_fix/evidence.sha256) 对本轮日志逐文件固定，[hash_and_preservation_check.txt](../artifacts/pilot/g2_review_fix/hash_and_preservation_check.txt) 记录配置只更新代码绑定、代码哈希一致以及 G1/算法/原实验和历史证据未改的核查。此后仅归档说明的提交不改变上述科学实现，最新 PR head 的 CI 状态以 PR Checks 为准。

### G2 七项逐项核查（正式批准仍待负责人）

| [G2 验收要求](05_quality_gates.md) | 本轮核查及证据 | 状态 |
|---|---|---|
| 独立记录 DSADS 作者复现尝试与真实结果/阻塞 | 固定作者版本、原 NPY 409、官方原包重建和三步真实训练均保留；完整论文成绩未复现 | 有界核验完成；完整准确率 NOT RUN |
| ERM、Mixup、SDMix 及必要对照统一接口 | 八方法统一训练、同骨干与预算，真实源域日志保留 | 完成 |
| 语义权重、极端类别、margin、梯度与消融测试 | 既有测试保留，补独立批准门禁和 CLI 测试；CUDA 无硬件而跳过 | CPU 范围验证；GPU SKIP |
| 至少一个实质扩展、数学与源域消融 | A/B/AB 均实现；负结果和首轮固定选择不变 | 完成，不保证增益 |
| 双向、三种子、指标与资源协议冻结 | 7/17/27、20 epoch 与全部协议字段逐项比对，只有预测代码绑定更新 | 完成，审批仍 pending |
| 正式目标测试未用于选择 | 真实目标零评测，待审配置在 I/O 前拒绝；获批路径只测合成数据 | 完成 |
| handoff_B 含命令、配置、失败与版本 | 本文、旧/新配置摘要、预期失败及修复后证据分别保留 | 交付材料齐备，接收者待签收 |

GPU 一致性未运行、完整论文准确率未复现、UCI-HAR 已观测最高 1.71 个百分点重跑波动（根因 UNKNOWN）的限制继续保留；不能据源域短预实验声称稳定目标增益。这些限制已在原审核评论中披露，未被本轮修复“消除”。

### 留给阶段 C 的必验接收条件（本轮不执行）

- [ ] 负责人正式批准 G2；成员 B 在新工作树独立复跑最小源路径并签收。
- [ ] 目标管理员按 G1 冻结协议导出：UCI-HAR 全部 30 人/10299 窗，PAMAP2 全部 8 个有效用户/7199 窗，核对双向目标来源和用户清单。
- [ ] 生成 NPZ 数据 SHA256 与来源/用户/窗口清单，核对完整性之后才正式评估；当前预测器的形状/来源名/标签范围检查不能代替全量完整性验收。
- [ ] 目标标签不回流训练、超参/方法选择或早停。三种子正式评测及统计制图由成员 B 在 G2 后负责。
