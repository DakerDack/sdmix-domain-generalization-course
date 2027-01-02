> **项目技术工作与交付已收官。** 最新归档入口见[收官说明](docs/final_closeout.md)；提交包和 Git 克隆的核验步骤见[提交源码说明](提交源码说明.md)。个人报告和模型权重采用私有归档，不纳入本公开仓库。

# SDMix 跨域活动识别：研究复现与扩展（课程大作业）

> 《智能网络与计算》大作业，指南题目 **07｜语义判别 Mixup 的跨域活动识别**。
> **当前为 G4 报告定稿，负责人已确认答辩完成。** G3、图8d/8e及最后一次[20/50轮有限预算对照](docs/course_delivery_v7/replay_v2_results.md)已完成，技术工作结束，不再启动训练。三位成员从[成员与AI交接单](reports/handoff/README.md)领取增补后的35页Word审阅稿。原G3正式结果和已汇报PPT保持不变，个人文字及实际分工仍须独立完成和确认。
>
> 请使用 `codex/course-delivery-v7` 分支。可直接告诉 AI「我是数据成员 A，请按 reports/handoff/README.md 帮我核对个人报告」，按需换成项目负责人或评测成员 C。请以[最新验收](docs/course_delivery_v7/acceptance_12.md)和[统一复现指南](docs/course_delivery_v7/reproduction.md)为准。查看[论文近似复现](docs/course_fill/semantic8_results.md)、[少样本微调](docs/course_delivery_v7/fewshot_results.md)及[目标无标签对齐](docs/course_delivery_v7/target_coral_results.md)时，请与原 G3 分开比较。

公开仓库：[交付分支](https://github.com/DakerDack/sdmix-domain-generalization-course/tree/codex/course-delivery-v7)。G0 检查、真实发布与失败记录见 [`docs/g0_acceptance.md`](docs/g0_acceptance.md)。

阶段 A 的真实交付与复现入口见 [`docs/handoff_A.md`](docs/handoff_A.md)；独立运行、数据/配置指纹、G1 逐项意见和失败记录见 [`docs/g1_acceptance.md`](docs/g1_acceptance.md)。审核 PR 为 [#1](https://github.com/DakerDack/sdmix-domain-generalization-course/pull/1)。

阶段 B 的方法、负结果、正式配置和接收命令见 [`docs/method_spec.md`](docs/method_spec.md)、[`docs/handoff_B.md`](docs/handoff_B.md)；审核草稿为 [PR #2](https://github.com/DakerDack/sdmix-domain-generalization-course/pull/2)。源域结果不能当作跨数据集目标成绩。

经负责人批准，2026-12-04 对提交邮箱元数据做了定向历史清理。文件、科学代码、配置和实验结果保持不变，相关提交 SHA 已更新；从新克隆复现 RF 前，先按 [`docs/privacy_rewrite.md`](docs/privacy_rewrite.md) 设置历史流水线 SHA 的兼容别名。旧 PR/缓存的服务端清理状态也记录在该文档中。

## 项目目标

在不利用目标测试域标签进行模型开发的前提下，基于两个公开数据集完成 Semantic-Discriminative Mixup (SDMix) 的可靠复现、域泛化比较、实质性扩展、消融实验与统计分析，并形成三位成员独立的大报告及一份团队答辩 PPT。目标是完整达到课程评分标准；不预先承诺任何性能提升或评分。

**团队组织：三人，项目负责人统筹；按 `成员 A → 项目负责人 → 成员 B` 串行接力。**

| 顺序 | 负责人 | 主要交付 | 质量门禁 |
|---|---|---|---|
| G0 | 项目负责人 | 规范、数据协议、冻结项目骨架 | G0 |
| A | 成员 A | UCI-HAR/PAMAP2 数据工程、组级切分、防泄漏、传统基线；DSADS 资源核验 | G1 |
| B | 项目负责人 | SDMix 论文复现、ERM/Mixup/SDMix/扩展模块、消融与正式配置冻结 | G2 |
| C | 成员 B | 双向跨数据集正式实验、统计与可视化、结果审计 | G3 |
| 最终 | 三人分别撰写；负责人审核 | 独立报告、团队 PPT、答辩与最终检查 | G4 |

**先读：**
1. [`AGENTS.md`](AGENTS.md)：给 Codex/自动编码助手的最高优先级项目规约。
2. [`docs/00_project_charter.md`](docs/00_project_charter.md)：团队制度和项目边界。
3. [`docs/01_assignment_requirements.md`](docs/01_assignment_requirements.md)：老师的硬性要求与评分。
4. [`docs/02_data_protocol.md`](docs/02_data_protocol.md)：数据契约、标签映射与无泄漏协议。
5. [`docs/03_experiment_plan.md`](docs/03_experiment_plan.md)：论文复现线、课程主实验线、扩展与消融。
6. [`docs/05_quality_gates.md`](docs/05_quality_gates.md)：每次交接的客观验收清单。
7. [`tasks/stage_A.md`](tasks/stage_A.md)、[`tasks/stage_B.md`](tasks/stage_B.md)、[`tasks/stage_C.md`](tasks/stage_C.md)：可直接交给各阶段执行者/Codex 的任务书。

## 数据和方法

- **课程主实验**：UCI-HAR 与 PAMAP2，三轴加速度、语义一致的活动标签；两个方向的跨数据集域泛化评测。
- **作者实现核验**：DSADS 跨用户实验是独立的复现线路，**不能替代**课程要求的两数据集主实验。
- **算法**：传统基线、ERM、普通 Mixup、SDMix、团队新增实质性扩展。可增加仅使用源训练域的 CORAL 对照；不得把目标无标签数据用于域泛化方法训练。
- **团队扩展**：稳健类别语义范围估计（A）、类别感知的域均衡 Mixup 配对（B）。双向结果与局限见[课程评测报告](docs/results_report.md)。
- **重点指标**：Macro-F1、Balanced Accuracy、Accuracy、类别/用户级指标、混淆矩阵、三个固定随机种子及至少一项资源指标。

> 原论文结果、基于作者代码的复现、统一课程协议下的团队对照、团队新增实验，必须分别标识，**不可混为一谈**。

## 仓库目录

```text
.
├─ AGENTS.md                       Codex 项目规则
├─ docs/                          项目规范、研究协议、风险与验收
├─ tasks/                         串行接力的三阶段任务书
├─ templates/                     交接、实验记录、个人分析模板
├─ configs/protocol.v1.json       当前协议草案（尚须 G0/G1 验证）
├─ scripts/validate_scaffold.py   验证文档骨架完整性
├─ src/                           阶段 A 数据/RF；阶段 B 模型、算法与训练接口
├─ tests/                         G0、数据/防泄漏与算法/整合测试
├─ original/                      原作者代码的获取说明，不重新分发
├─ data/                          原始数据（不提交 Git）
├─ artifacts/                     正式结果（默认不提交大型文件）
└─ reports/                       独立报告和团队 PPT 工作区
```

## 当前可执行命令

仅验证规划和目录文件，不运行模型：

```bash
python scripts/validate_scaffold.py
python -m unittest discover -s tests -p 'test_g0.py' -v
```

> 上述 G0 命令仅检查框架。使用 Python 3.12 或 3.13 执行 `python scripts/verify_course_final.py` 离线核对论文近似复现的主表与图级记录。课程正式结果另见 [G3 交接](docs/handoff_C.md)。

## 历史 G0 发布与阶段 A 入口（G4 不执行）

仓库已使用本机 Git Credential Manager 保存的 DakerDack 凭证完成认证与发布，**不需要安装 GitHub CLI**。后续正常网络环境下，运行以上 G0 检查、人工审阅并提交修改后，可直接推送：

```bash
git push -u origin main
```

本次原生 Git HTTPS 连接多次重置，实际采用 GitHub 官方 Git 数据接口同步文件树与提交，逐项验证 SHA，并保留本地原始历史和远端初始化历史；远端分支仅快进更新。具体证据见 G0 记录。凭证未写入文件、仓库或日志。

已有 GitHub CLI 的环境也可以选择现有辅助脚本；它们不是仓库运行或后续推送的前置条件：

```powershell
powershell -NoProfile -File scripts/publish_with_gh.ps1
```

```bash
bash scripts/publish_with_gh.sh
```

脚本只发布已提交的干净 `main`，复用已存在的公开仓库，仅在确认仓库不存在时创建；遇到其他远端历史导致的推送冲突会停止，不强推。现有私有仓库须先审阅其内容，不自动公开。

成员 A 按最终 Commit SHA 在新工作树运行 G0 检查并确认接收，再依 [`tasks/stage_A.md`](tasks/stage_A.md) 开始阶段 A。G1 前不得进入 B，G2 前不得进入 C。

## 来源

- 论文：Wang Lu et al., *Semantic-Discriminative Mixup for Generalizable Sensor-based Cross-domain Activity Recognition*, IMWUT 2022. <https://arxiv.org/abs/2206.06629>
- 参考实现：<https://github.com/microsoft/robustlearn/tree/main/sdmix>
- 数据：<https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones>、<https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring>、<https://archive.ics.uci.edu/dataset/256/daily+and+sports+activities>
- 课程要求：团队收到的《智能网络与计算》大作业选题指南（内部材料，仅摘录任务性要求，不再分发 PDF）。

## 公开仓库与数据许可

不得提交原始数据、未经授权的原论文 PDF、教师原始选题 PDF、作者第三方源码（除非明确核查可再分发）、模型权重、个人敏感信息或 API 密钥。引用和依赖必须单独标明许可。项目自身代码的开源许可证由负责人确认后补充。
