# G0 本地审阅与公开仓库发布记录

- 日期：2026-12-04（Asia/Shanghai）。
- 执行范围：公开仓库初始化、G0 文档与工程检查；没有进入阶段 A/B/C。
- 指定远端：https://github.com/DakerDack/sdmix-domain-generalization-course 。
- **总体状态：BLOCKED（GitHub CLI 未安装或登录；创建、推送、线上 CI 未执行）。本地 G0 检查通过，正式远端交接尚未完成。**
- 实际上传文件数：**0**；本地待发布文件共 37 个，完整清单见 [g0_tracked_files.txt](g0_tracked_files.txt)。

## 版本与证据

- 原始快照提交：`9a828917f1698fed52caaa25be94b31adcc34953`，完整保留接管时的 32 个文件；接管前不存在 `.git`。
- 最终本地提交由交付消息提供；接收者应使用该完整 SHA checkout。仓库内可用 `git rev-parse HEAD` 查询，避免提交文档自引用自身 SHA。
- 候选配置：`configs/protocol.v1.json`，`0.1-draft` / `PROPOSED_NOT_VALIDATED`；内容未修改。
- 配置 SHA256：`bdc3169ce38e84a3ddb17165775c2cc699e88ba5ad1dda9964200ce6dd5d1e49`。
- 本地环境：Windows、Python 3.10.9、Git 2.45.1.windows.1、PowerShell、Git for Windows Bash。未安装任何训练依赖。
- 提交使用公开 GitHub 账号的 noreply 邮箱；未使用本机全局配置的个人邮箱。
- 文件内容哈希见根目录 `MANIFEST.sha256`，不包含清单自身；`.gitattributes` 固定文本 LF，便于跨平台核对。
- 自动检查输出见 [g0_validation.txt](g0_validation.txt)。发布脚本测试使用模拟命令，其通过不代表 GitHub 发布成功。

## G0 四项规范检查

| 条目（对应质量门禁） | 本地结论 | 依据 |
|---|---|---|
| 项目目标、三人串行顺序、个人报告要求明确 | PASS | 已完整阅读 README、AGENTS、docs 全部 10 份规范、三份任务书及模板；三人各写完整报告 |
| 数据协议初稿、标签映射、源/目标隔离已审阅 | PASS（仅候选规范） | 六类映射在文档与 JSON 中一致；目标域仅最终冻结评估；25 Hz/64 点等候选继续待 G1 实测 |
| 阶段 A/B/C 职责、禁区与交付物固定 | PASS | 成员 A → 项目负责人 → 成员 B；G1 前不进入 B，G2 前不进入 C；任务书内容未修改 |
| 待发布文件无私人数据或违规许可材料 | PASS（本地内容审查） | 全部为文本规范、脚本及 G0 测试；未包含原始数据、权重、论文/教师 PDF、第三方源码或已识别密钥；没有替负责人选择开源许可证 |

以上仅判定 G0 的本地规范与工程条件。GitHub 发布、可独立获取的远端 Commit，以及接收者独立复现/接收确认仍未满足；不能据此宣布全部交接流程通过。

## 实际修复

1. `.gitignore` 原先忽略整个 `experiments/`，与阶段 C 允许开发 `experiments/final/` 冲突；改为只忽略其中的运行产物/权重目录。数据目录只公开 README，补充权重、归档、凭证与私有文件规则，第三方 checkout 默认留在本地。
2. 两个发布脚本原先无条件创建仓库并自动 `git add .`；现在明确账号与仓库，只发布已提交、干净的 `main`，查询并复用已有公开仓库，仅在明确不存在时创建。认证/网络错误、其他 origin、私有仓库、推送失败均停止，不强推。
3. 原 G0 校验只检查 20 个文件和少量 JSON 条件；现在检查全部 37 个必需文件、候选协议约束、文件 SHA256 和本地 Markdown 链接。接管时原始 31 条哈希全部匹配，未发现已有文件缺失或 Markdown 断链。
4. 增加 G0 回归检查与 CI 命令，并固定文本换行。未更改任务书、标签映射、人员分工、实验设计或后续门禁要求。

## 真实运行与失败记录

- 接管时：`python scripts/validate_scaffold.py` 通过（旧版 20 文件检查）；原始哈希 31/31 匹配。
- 回归检查先运行旧实现：FAILED，共 22 个子场景失败；包括确认的发布/忽略/缺失文件/断链问题，以及沙箱内 Bash 无法建立 signal pipe 的环境错误。未把这些失败记为模型或实验失败。
- 修复后：4 组 G0 测试通过，包含 PowerShell/Bash 各 10 个发布场景，另检查忽略规则、缺失文件和断链。Bash 的沙箱限制通过已批准的正常本机测试执行解决；不涉及 GitHub 写入。
- GitHub 只读探测最初被沙箱代理拒绝；正常网络访问后，账号 API 返回 `DakerDack`（公开 ID `272972788`），仓库 API 返回 HTTP 404。未登录查询的 404 不能排除同名私有仓库。
- `gh` 不在 PATH、标准安装位置或已检查的 GitHub CLI 安装记录中；常用登录配置与 GitHub 令牌环境变量均不存在。未读取、导出或尝试复用其他应用的凭证。
- 数据下载、解析、防泄漏模型测试、RF、SDMix、统计实验及模型指标：**NOT RUN**。
- GitHub 创建、推送、线上 Actions：**NOT RUN / BLOCKED**。

## 阶段 A 接收条件与解除阻塞

**可以准备阶段 A，尚不具备完整的正式远端交接条件。** 成员 A 的任务仍为 [stage_A.md](../tasks/stage_A.md)，不提前运行。

1. 项目负责人在本机安装 GitHub CLI，以 DakerDack 完成 `gh auth login --hostname github.com`；不要把令牌发到聊天或提交仓库。
2. 在本项目运行 README 的 G0 检查，确认 `main` 干净后运行 `powershell -NoProfile -File scripts/publish_with_gh.ps1`（或 Bash 版本）。已有非空远端如发生历史冲突，应先审阅并保留其历史，不得强推。
3. 核实远端为 Public，远端 `main` SHA 与本地一致，并检查实际上传清单及线上 CI。
4. 成员 A 在新工作树 checkout 最终 SHA，独立运行两条 G0 检查并记录接收意见；随后创建 `stage/a-data`，执行阶段 A，完成 G1 后再交负责人。

接收者确认：**PENDING**。此记录不代替成员 A 的独立验收，也不代表 G1/G2/G3/G4 通过。
