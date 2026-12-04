# G1 独立复现与阶段 A 验收意见

- 日期：2026-12-04（Asia/Shanghai）。执行：项目负责人授权的独立接收复核。
- 随后的邮箱隐私清理只更新了 Git 元数据及引用兼容步骤；本报告的原始运行/批准 SHA 保留为历史证据。当前提交映射、重新克隆后的兼容命令及 GitHub 缓存清理状态见 [privacy_rewrite.md](privacy_rewrite.md)。
- **技术验收：PASS。项目负责人已明确确认 G1 批准与合并，阶段 A 交接正式完成；本次不进入阶段 B。**
- 原始交付：`stage-a` / `603f4102afbbff96027a620f39e06bf84b74b547`。成员 A 的代码和实验记录均保留，没有修改数据或 RF 算法实现。
- 审核 PR：[PR #1](https://github.com/DakerDack/sdmix-domain-generalization-course/pull/1) 已按负责人确认，以保留全部祖先历史的 merge commit `8bd68ccaa101254ac78fa23c1cb85f14ee849ed6` 合并。获准的 PR head 为 `fe12d1e59762f869f9eab3ed6767b346b0b7482c`，其最终 G0/G1 checks 均通过；原 `stage-a` 分支保留。
- 正式批准日期：2026-12-04（Asia/Shanghai）；批准人：项目负责人，本会话明确确认。冻结标签为 `g1-data-v1`，指向合并后补齐批准记录的提交；科学代码、数据版本及配置与获准 PR 相同。
- 独立通过的 [G1 run 47315355469](https://github.com/DakerDack/sdmix-domain-generalization-course/actions/runs/47315355469)：workflow head `1772a35f3e0027590915fce13125f1b02bd8a64b`；实际 checkout 的 PR 合并校验提交为 `6260ccc25becf717f4c5e83e2355ff8cc83d9261`。
- 本报告后续批准记录沿用同一科学代码。最终冻结提交可用 `git rev-parse g1-data-v1` 查询；不能将 CI 的临时合并校验 SHA 误认为实际发布提交。

## 独立运行条件与证据

在全新 checkout 中使用 Ubuntu 24.04、Python **3.13.7**，按成员 A 的四个固定依赖安装：NumPy 2.3.4、SciPy 1.16.3、Pandas 2.3.3、scikit-learn 1.7.2。`pip check`、20 项数据测试、真实原包解析、smoke 和 RF 重跑全部实际执行。另一个独立本地环境也已通过依赖检查、20 项数据测试和 G0 校验。

完整轻量证据位于 [g1_acceptance_20261204](../artifacts/data_manifest/g1_acceptance_20261204/acceptance_summary.json)：实际 RF JSON、测试/审计/运行日志、环境锁文件、作者链接探测与失败记录。证据已入 Git，后续不依赖 Actions 产物的保留期限。原始数据、模型权重、完整私有审计数据及个人工作站路径不提交。

下载的 Actions 证据归档 SHA256 为 `3642db6bc7d28a8a83bd73cd4550f0da70978fbed16091557717dfc7e2027f79`，与 GitHub 返回的 artifact digest 一致；artifact ID `15829838792`。逐文件摘要见同目录 `evidence.sha256`。

## G1 七项检查

| G1 条目 | 独立结论与证据 |
|---|---|
| UCI-HAR、PAMAP2 真实解析、字段、单位与样本量 | PASS：从官方重新获取原包并校验 CRC/SHA256；完整数据审计通过；单位换算和胸部列选择保持成员 A 实现 |
| 共同标签、受试者×活动覆盖 | PASS：执行原始记录/标签审计与两条产窗路径，输出分组覆盖；源训练/验证各六类计数与原交付一致，异常/空类排除规则未改变 |
| `[N,3,T]` 与标签、用户、来源、记录接口 | PASS：两个方向各读取训练/验证 `16×3×64` batch，有限值、dtype 和元数据约束由实际流水线断言及测试验证；UCI 连续记录仍明确为 `unknown` |
| 分组、窗口边界、训练统计量和目标隔离 | PASS：20 项测试；两次真实 RF 预检；UCI 21 折和 PAMAP2 6 折的训练统计独立核对；两个方向均拒绝目标数据请求 |
| RF 真实源域指标及 CV 方差 | PASS：两条源域 RF 重新拟合；两个候选、三种子、外层源验证、内层均值/方差及全部已发布混淆矩阵与原提交完全一致 |
| DSADS 作者文件与可执行备选 | PASS：独立 Range GET 两次 HTTP 409 / PublicAccessNotPermitted；已有官方原包重建脚本，通道/标签布局单测通过；全量重建仍 NOT RUN，不阻塞课程主线 |
| 提交、配置、命令、日志、失败与限制 | PASS：原交付和独立 run 均固定 SHA；源码/配置哈希经比对；失败项另存；接收者复现路径如下 |

上述独立复核已获项目负责人确认，作为正式 G1 交接依据。下一阶段负责人以冻结标签和下列数据/配置指纹接收。

## 版本与数据指纹

| 文件/数据 | SHA256 |
|---|---|
| `configs/protocol.v1.json`（标签契约未修改） | `bdc3169ce38e84a3ddb17165775c2cc699e88ba5ad1dda9964200ce6dd5d1e49` |
| `configs/data/stage_a.v1.json` | `650555d8a384119706b3de640bb4d1e764369fc4d6b825afd4b8467f71168e08` |
| `configs/data/stage_a_rf.v1.json` | `e275173ff6653436094c55b30d17643e08b97e62b129df67e50c094e5a319c8a` |
| UCI-HAR 官方外层 ZIP，61,005,872 字节 | `c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031` |
| PAMAP2 官方外层 ZIP，688,226,940 字节 | `76b3580bd5a804121f507717cb498c66a312ef5c774f4a78ac470e6558add352` |

G1 已正式批准，以 `g1-data-v1` 及上述数据/配置指纹作为下一阶段的冻结输入。25 Hz、64 点、PAMAP2 胸部 ±16g 和源用户分组均已按该版本独立复现；未启用 50 Hz 敏感性候选或开展新搜索。`configs/protocol.v1.json` 保留原始候选元数据及标签契约，实际冻结的处理设置以 `configs/data/stage_a.v1.json` 为准。

## 重新得到的源域结果

| 源数据集 | 训练/验证窗数 | 训练/验证用户 | 内层折数 | Accuracy | Macro-F1 | Balanced Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| UCI-HAR | 7352 / 2947 | 21 / 9 | 21 | 85.10% | 84.88% | 84.74% |
| PAMAP2 | 5450 / 1749 | 6 / 2 | 6 | 71.87% | 71.50% | 73.08% |

均值来自种子 7/17/27。两个源数据集的三种子指标、类别报告、混淆矩阵，以及内层候选的均值、标准差、方差均与原提交逐项相同。CI 预先设定的跨平台主指标容差为 0.1 个百分点，实际差值均为 **0**。

**这是源数据集内部的跨用户验证，不是 UCI-HAR↔PAMAP2 的最终目标域成绩。** 指标不证明 SDMix 复现成功或扩展有效。原作者训练、目标域正式评估及阶段 B/C 仍为 NOT RUN。

## 可复制的最小路径

Windows 应显式选择 Python 3.13，避免系统默认 Python 版本与固定依赖不兼容。先 `git checkout g1-data-v1`，然后：

```powershell
py -3.13 -m venv .venv
$stagePython = '.\.venv\Scripts\python.exe'
git update-ref refs/replace/6879bb3d87a45fa7dcd09f6445370e4ad10965c8 711a977426ddf9ff7fe776e6d98b09100a61e99a
& $stagePython -m pip --isolated install --index-url https://pypi.org/simple -r configs/data/requirements-audit.txt
& $stagePython -m pip check
& $stagePython -m unittest discover -s tests/data -p 'test_*.py' -v
& $stagePython -m src.data.acquire uci_har
& $stagePython -m src.data.acquire pamap2
& $stagePython -m src.data.audit
& $stagePython -m src.data.smoke uci_har_to_pamap2 --batch-size 16
& $stagePython -m src.data.smoke pamap2_to_uci_har --batch-size 16
& $stagePython -m src.baselines.rf_audit uci_har_to_pamap2
& $stagePython -m src.baselines.rf_audit pamap2_to_uci_har
& $stagePython -m src.baselines.rf uci_har_to_pamap2
& $stagePython -m src.baselines.rf pamap2_to_uci_har
```

完整自动运行入口为 `.github/workflows/g1-acceptance.yml`。自定义源根的只读挂载和数据管理员版本要求沿用 [handoff_A](handoff_A.md)。真实运行会重建本地证据/汇总，检查时须区分原交付记录与新运行记录。

## 失败、修复和剩余边界

- 本地原包传输因带宽超时，完整真实数据复现改在独立 CI runner 执行；未把本地残缺文件当成原始数据。完整本地诊断留在忽略路径，公开摘要见 [failures.txt](../artifacts/data_manifest/g1_acceptance_20261204/failures.txt)。
- 首次 [run 47315011822](https://github.com/DakerDack/sdmix-domain-generalization-course/actions/runs/47315011822) 在 Python setup 失败：Ubuntu 26.04 不提供固定的 3.13.7 构建。依据官方版本清单固定到 Ubuntu 24.04 后重跑成功；没有改动模型、数据或依赖选择来获得更好的指标。
- 修正 README 中阶段 A 尚未实现的过时状态，并显式指定 Windows 的 Python 3.13 环境。没有重构相邻算法代码。
- 源/目标隔离为应用接口约束，仍非操作系统权限沙箱；G2 前的目标域禁用要求继续有效。PAMAP2 外层仅两位用户；种子波动不代表总体用户不确定性。数据许可与设备位置/方向差异沿用成员 A 的明确限制。
- 负责人已确认 G1 放行与合并；`g1-data-v1` 固定阶段 A 交付。后续协议或已验收实现如需变更，沿用变更申请及影响分析流程。本次未进入阶段 B。
