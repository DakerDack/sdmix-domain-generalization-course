# 阶段 A · Codex 启动提示词（成员 A）

> 本文件是**可直接复制给 Codex 的执行指令**；详细验收规范以 [阶段 A 任务书](stage_A.md)、[AGENTS.md](../AGENTS.md) 和 [G1 质量门禁](../docs/05_quality_gates.md) 为准。
>
> 状态：**仅准备执行**。本文件不代表已完成数据下载、基线训练或 G1 验收。

## 发给 Codex 的提示词

请正式接手《智能网络与计算》第 07 题 SDMix 项目的**阶段 A（数据工程与传统基线）**。

项目仓库：https://github.com/DakerDack/sdmix-domain-generalization-course

你是成员 A 的编码助手。本阶段由成员 A 独立执行，最终由项目负责人审核 PR。**不得提前执行阶段 B 或 C，也不得代替负责人批准 G1。**

### 0. 接收项目及核验 G0

1. 在独立本地工作目录 clone 此公开仓库；如当前目录已经是正确仓库，则先检查 `git remote -v`、工作区状态、默认分支与远端最新提交，不要覆盖未提交变更。
2. 从**当前远端 `main` 最新提交**建立工作分支 `stage/a-data`。如果已有同名分支，先检查状态及历史，安全复用，禁止强推、重置或覆盖他人的工作。
3. 完整阅读以下文件，不要只阅读本提示词：
   - `AGENTS.md`
   - `README.md`
   - `docs/00_project_charter.md`
   - `docs/01_assignment_requirements.md`
   - `docs/02_data_protocol.md`
   - `docs/03_experiment_plan.md`
   - `docs/04_risk_register.md`
   - `docs/05_quality_gates.md`
   - `tasks/stage_A.md`
4. 实际运行并保存 G0 检查结果：

   ```bash
   python scripts/validate_scaffold.py
   python -m unittest discover -s tests -p "test_g0.py" -v
   ```

5. 核实 G0 状态、仓库版本和分支，并记录实际 Git SHA。G0 只是**文档骨架验证**，不表示数据或算法可用。

### 1. 执行阶段 A 的全部 P0 任务

以 `tasks/stage_A.md` 为正式任务说明，不得删减：

- 实际获取、校验并解析 **UCI-HAR、PAMAP2** 两个课程主数据集；核验数据来源、许可、大小/哈希、字段及参与者分布。
- 核验 **DSADS 作者预处理数据**是否可获取；如果不可用，保留真实错误和基于官方数据重建的备选方案，但不要因此阻塞课程主线。
- 核对两个主数据集的六类共同活动标签、三轴加速度通道、传感器位置、单位、采样率、连续记录边界和类别覆盖。**25 Hz/64 点仅为候选，不能未经验证直接固定。**
- 建立可重复运行的数据解析、重采样/窗口化、训练集归一化、数据清单和加载接口；约定 `X: float32[N,3,T]`，及 `y, subject_id, domain_id, dataset_id, record_id, split`。
- 在**用户/记录分组约束下先划分再窗口化**，对已有窗口的来源边界保持谨慎；禁止相邻重叠窗口随机拆分到训练/验证。
- 课程主线为 **UCI-HAR → PAMAP2** 和 **PAMAP2 → UCI-HAR**，目标数据集只用于最终封存评测，不能用于选择特征、归一化参数、模型或超参数。
- 实现并实际运行分组与防泄漏测试，包括参与者隔离、窗口边界、类别映射、输入有限值、重复样本/索引及目标信息隔离。
- 实现 **Random Forest** 传统基线，报告源域分组验证下的 Macro-F1、Balanced Accuracy、类别召回率和交叉验证波动；保存真实配置、种子、日志与指标。

不得编造缺失元数据、实验成绩或下载记录；无法完成时以 `BLOCKED` 或 `NOT RUN` 标记，并保留定位信息。

### 2. 严格限定修改范围

本阶段只开发数据工程与传统基线。通常允许修改：

- `src/data/`
- `src/baselines/`
- `configs/data/`
- `tests/data/`
- `artifacts/data_manifest/`（仅非敏感、小型元数据）
- `artifacts/baselines/`（仅可公开的轻量结果及元数据）
- `docs/handoff_A.md`

不得修改 SDMix 算法、深度训练模块、阶段 B/C 任务书或冻结的数据/评分规则。需要调整统一协议时，先提交有依据的变更申请，由负责人决定，不得私自改写已确认约束。

不要将原始数据、模型权重、大型缓存、访问密钥、个人信息或未经许可的第三方材料推送到公开仓库。检查 `.gitignore` 和 `git diff --cached`。

### 3. 完成 G1 验收并交接

1. 在实际运行后，逐项核对 `docs/05_quality_gates.md` 的 **G1** 要求；任何未完成项必须说明原因，不要擅自宣布通过。
2. 用 `templates/handoff_template.md` 完成 `docs/handoff_A.md`，至少包括：实际数据来源和版本、数据接口、用户级切分、复现实验命令、随机种子、基线结果、测试输出、失败记录、数据许可与限制、文件路径、Git SHA 及接收者最小运行示例。
3. 在 `stage/a-data` 分支提交所有合规、必要的代码与文档；推送到 GitHub 并向 `main` 创建 Pull Request。**不得自行合并 PR。**
4. 最终只报告已核实的成果，并提供：
   - PR 链接与提交 SHA
   - G0 接收检查结果
   - G1 逐项 PASS / FAIL / BLOCKED
   - 实际数据质量与 Random Forest 基线指标及日志路径
   - 需要项目负责人决策的事项
   - 下一阶段接手者的独立复现步骤

### 4. 工作方式

请在当前任务中独立持续完成可以执行的步骤，优先解决实际阻塞，不要每完成一个小步骤就要求人工确认；但**权限授权、数据协议变更、需删除历史成果、会泄露私有数据或涉及不可逆操作**时必须停止并说明。不得绕过 GitHub 认证；没有 `gh` 时可使用已有 Git 凭证和受支持的 GitHub API，不强行要求安装 CLI。

这项任务仅在 G1 交付材料真实、可检查时才算完成。**本轮不进入 SDMix 算法创新或正式跨域模型评测。**
