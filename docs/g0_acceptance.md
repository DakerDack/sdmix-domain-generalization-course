# G0 验收与公开仓库发布记录

- 日期：2026-12-04（Asia/Shanghai）。
- 执行范围：公开仓库初始化、G0 文档与工程检查；没有进入阶段 A/B/C。
- 公开远端：[DakerDack/sdmix-domain-generalization-course](https://github.com/DakerDack/sdmix-domain-generalization-course)。默认分支 `main`。
- **总体状态：G0 PASS。仓库已公开发布，首次 GitHub Actions 已通过；成员 A 独立接收确认仍为 PENDING。**
- 实际上传文件数：**37**，完整清单见 [g0_tracked_files.txt](g0_tracked_files.txt)。凭证、原始数据、模型权重及本地传输辅助文件未上传。

## 版本与证据

- 原始快照提交：`9a828917f1698fed52caaa25be94b31adcc34953`，完整保留接管时的 32 个文件；接管前不存在 `.git`。
- 最终提交由交付消息提供；本地与远端 `main` 应一致。接收者应使用该完整 SHA checkout。仓库内可用 `git rev-parse HEAD` 查询，避免提交文档自引用自身 SHA。
- 首次发布提交：`99f544b4365470531764869a2d283202ceae884d`，包含原始快照与本地修复两个原始提交（SHA 均未改变），以及远端初始化提交 `2f2142b42a7c8aba42271e2b83f5411200a81932`。合并前后 37 文件的树完全一致，没有强制覆盖历史。
- 首次线上检查：[G0 scaffold check / run 47292327450](https://github.com/DakerDack/sdmix-domain-generalization-course/actions/runs/47292327450)，对应首次发布提交，结论 `success`。本记录的后续修订也会触发同一检查；最终提交的运行链接由交付消息提供。
- 候选配置：`configs/protocol.v1.json`，`0.1-draft` / `PROPOSED_NOT_VALIDATED`；内容未修改。
- 配置 SHA256：`bdc3169ce38e84a3ddb17165775c2cc699e88ba5ad1dda9964200ce6dd5d1e49`。
- 本地环境：Windows、Python 3.10.9、Git 2.45.1.windows.1、PowerShell、Git for Windows Bash。未安装任何训练依赖。
- 提交使用公开 GitHub 账号的 noreply 邮箱；未使用本机全局配置的个人邮箱。
- 文件内容哈希见根目录 `MANIFEST.sha256`，不包含清单自身；`.gitattributes` 固定文本 LF，便于跨平台核对。
- 自动检查输出与实际发布补充证据见 [g0_validation.txt](g0_validation.txt)。发布脚本测试使用模拟命令；真实发布另以远端提交、文件树和线上 CI 核验。

## G0 四项规范检查

| 条目（对应质量门禁） | 本地结论 | 依据 |
|---|---|---|
| 项目目标、三人串行顺序、个人报告要求明确 | PASS | 已完整阅读 README、AGENTS、docs 全部 10 份规范、三份任务书及模板；三人各写完整报告 |
| 数据协议初稿、标签映射、源/目标隔离已审阅 | PASS（仅候选规范） | 六类映射在文档与 JSON 中一致；目标域仅最终冻结评估；25 Hz/64 点等候选继续待 G1 实测 |
| 阶段 A/B/C 职责、禁区与交付物固定 | PASS | 成员 A → 项目负责人 → 成员 B；G1 前不进入 B，G2 前不进入 C；任务书内容未修改 |
| 公开文件无私人数据或违规许可材料 | PASS（内容审查与远端树核验） | 全部为文本规范、脚本及 G0 测试；未包含原始数据、权重、论文/教师 PDF、第三方源码或已识别密钥；没有替负责人选择开源许可证 |

G0 四项规范检查及公开仓库初始化已完成，具备交给成员 A 执行阶段 A 的条件。执行者已在全新本地克隆验证最小路径，线上 Linux CI 亦通过。成员 A 本人的独立复现与接收确认须由其完成，本记录不代签。

## 实际修复

1. `.gitignore` 原先忽略整个 `experiments/`，与阶段 C 允许开发 `experiments/final/` 冲突；改为只忽略其中的运行产物/权重目录。数据目录只公开 README，补充权重、归档、凭证与私有文件规则，第三方 checkout 默认留在本地。
2. 两个发布脚本原先无条件创建仓库并自动 `git add .`；现在明确账号与仓库，只发布已提交、干净的 `main`，查询并复用已有公开仓库，仅在明确不存在时创建。认证/网络错误、其他 origin、私有仓库、推送失败均停止，不强推。
3. 原 G0 校验只检查 20 个文件和少量 JSON 条件；现在检查全部 37 个必需文件、候选协议约束、文件 SHA256 和本地 Markdown 链接。接管时原始 31 条哈希全部匹配，未发现已有文件缺失或 Markdown 断链。
4. 增加 G0 回归检查与 CI 命令，并固定文本换行。未更改任务书、标签映射、人员分工、实验设计或后续门禁要求。
5. 纠正此前仅凭缺少 `gh` 就认定认证受阻的判断：本机实际已有 Git Credential Manager 凭证，已用于正常 GitHub API 认证与公开发布；README 不再要求安装 CLI。

## 真实运行与失败记录

- 接管时：`python scripts/validate_scaffold.py` 通过（旧版 20 文件检查）；原始哈希 31/31 匹配。
- 回归检查先运行旧实现：FAILED，共 22 个子场景失败；包括确认的发布/忽略/缺失文件/断链问题，以及沙箱内 Bash 无法建立 signal pipe 的环境错误。未把这些失败记为模型或实验失败。
- 修复后：4 组 G0 测试通过，包含 PowerShell/Bash 各 10 个发布场景，另检查忽略规则、缺失文件和断链。Bash 的沙箱限制通过已批准的正常本机测试执行解决；不涉及 GitHub 写入。
- GitHub 只读探测最初被沙箱代理拒绝；正常网络访问后，账号 API 返回 `DakerDack`（公开 ID `272972788`），仓库 API 返回 HTTP 404。未登录查询的 404 不能排除同名私有仓库。
- 此前检查发现未安装 `gh`，但遗漏了系统 Git 凭证管理器。负责人补充说明后，`git credential-manager github list` 确认已有 DakerDack；通过 Git 标准凭证接口在进程内取得认证信息，GitHub `/user` 返回 HTTP 200，账号与公开 ID 匹配。没有安装 CLI，也未在文件或日志中存放令牌。
- 认证后仓库查询为 HTTP 404，随后创建 Public 仓库，未重复创建。原生 `git push` 遇到 `Recv failure: Connection was reset`；切换 HTTP/TLS 后仍失败，备用官方地址测试也超时。相关失败保留在日志，未将原生推送写成成功。
- 官方 Git 数据 API 路径成功：空仓库先经 Contents API 创建初始分支，再上传原始文件树和提交，逐个比对原始提交 SHA；将远端初始化历史与本地历史合并，用 `force=false` 快进更新 `main`。首次发布树与本地一致，Public/default branch/main SHA 与线上 CI 均已核对。
- 数据下载、解析、防泄漏模型测试、RF、SDMix、统计实验及模型指标：**NOT RUN**。
- GitHub 创建与 API 发布：**PASS**；原生 Git HTTPS 推送：**FAILED**；首次线上 Actions：**PASS**。这不代表任何数据或模型实验通过。

## 阶段 A 接收步骤

**具备将阶段 A 交给成员 A 的条件。** 成员 A 的任务仍为 [stage_A.md](../tasks/stage_A.md)。本次未替成员 A 开展数据工作。

1. 从公开仓库 clone，在新工作树 checkout 交付消息中的最终完整 SHA。
2. 使用 Python 3.10+、PowerShell 和 Bash（Windows 可用 Git for Windows）运行 `python scripts/validate_scaffold.py` 与 `python -m unittest discover -s tests -p 'test_g0.py' -v`。此路径无需数据或训练依赖。
3. 确认配置 SHA256 与本记录一致，检查文件清单和对应提交的线上 CI，并记录接收意见。
4. 创建 `stage/a-data`，按任务书执行阶段 A；完成 G1 后再交负责人。G1 前不得进入 B，G2 前不得进入 C。

接收者确认：**PENDING**。此记录不代替成员 A 的独立验收，也不代表 G1/G2/G3/G4 通过。
