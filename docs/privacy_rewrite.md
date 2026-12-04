# 提交邮箱隐私修复与历史引用兼容

## 授权与已完成范围

2026-12-04（Asia/Shanghai），项目负责人在获知提交邮箱进入公开 Git 元数据后，明确确认执行针对该邮箱的历史改写及 GitHub 缓存清理方案。这是一次限定授权，不更改后续的历史保护规则，也不推进阶段 B。

审计确认有两条提交直接包含该邮箱，其中较早一条是阶段 A 启动说明。其后续提交需要随父提交 SHA 一起调整，共重写 **9 个提交**。逐一核对了每对新旧提交的 tree SHA：**全部完全相同**。数据、源代码、测试、配置内容和实验结果均未改动。原始 GitHub 合并签名随元数据改写失效，重写后的该提交不再声称保有原签名。

公开的 `main`、`stage-a`、`review/g1-stage-a` 及 `g1-data-v1` 标签已按映射更新；原有文件与提交拓扑保留。完整新旧 SHA 对应关系见 [history_rewrite_map.json](history_rewrite_map.json)。本地另有 Git 忽略目录中的修复前备份，含旧元数据，不能再次上传。

后续文档补充只记录本次批准、引用兼容与清理状态。`g1-data-v1` 指向包含这些说明的当前发布提交，查询方式为 `git rev-parse g1-data-v1`。原 G1 运行记录和公开小型证据不改写为新运行结果，历史 SHA 的含义通过映射解释。

## 新克隆如何运行冻结的 RF 配置

冻结文件 `configs/data/stage_a_rf.v1.json` 仍保留原始流水线提交 SHA。为保持该配置内容和 SHA256 不变，在新克隆中为其设置 Git 历史别名，指向文件树完全相同、已清理署名的流水线提交：

```bash
git checkout g1-data-v1
git update-ref refs/replace/6879bb3d87a45fa7dcd09f6445370e4ad10965c8 711a977426ddf9ff7fe776e6d98b09100a61e99a
```

然后按 [handoff_A.md](handoff_A.md) 执行审计、smoke 和 RF 命令。该别名只让 Git 能解析冻结配置中的历史标识，不重新引入旧的邮箱对象。G1 workflow 也明确执行此步骤。已有旧克隆应优先新克隆；避免把旧分支或标签再次推回远端。

以下三个配置的内容及 SHA256 保持原值：

- 标签契约：`bdc3169ce38e84a3ddb17165775c2cc699e88ba5ad1dda9964200ce6dd5d1e49`。
- 数据设置：`650555d8a384119706b3de640bb4d1e764369fc4d6b825afd4b8467f71168e08`。
- RF 设置：`e275173ff6653436094c55b30d17643e08b97e62b129df67e50c094e5a319c8a`。

## 尚未完成的 GitHub 侧清理

**分支/标签改写不等于彻底擦除。** GitHub 的历史提交 URL、已合并 PR 的内部引用及缓存可能继续保留旧对象；其他人已有的克隆或 fork 也不受本次远端引用更新控制。GitHub 官方要求，无法通过撤销令牌解决的此类数据清理，需通过 [GitHub Support](https://support.github.com/) 申请评估。GitHub 会按其敏感数据政策决定是否受理，不能保证其删除邮箱元数据。

PR #1 的历史合并字段和只读引用属于 GitHub 服务端管理范围。本次未伪造它们已更新，也未尝试绕过认证修改内部引用。已准备包含仓库、首个变更提交、受影响 PR 数量和数据类型的申请稿，不包含邮箱的实际值；实际提交需使用已登录的 GitHub Support 网页会话。当前可用 Git API 凭证不代表该网页会话已认证。

官方依据：[Removing sensitive data from a repository](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository)。

## 防止再次出现

本仓库本地提交身份继续固定为 GitHub noreply，发布前检查实际作者/提交者字段。GitHub 网页或默认服务端合并不采用本地 `user.email`；如需使用这些入口，先在 [邮箱设置](https://github.com/settings/emails) 启用 **Keep my email addresses private**。仅隐藏个人资料页邮箱不能证明合并署名已经安全；未核实时使用显式 noreply 身份创建合并对象。

官方依据：[Setting your commit email address](https://docs.github.com/en/account-and-profile/how-tos/email-preferences/setting-your-commit-email-address)。

## 验证证据

在只传输清理后可达对象的新克隆中，确认原始两条邮箱提交和旧流水线对象均不存在；设置历史别名后，冻结流水线版本检查、20 项数据单测、4 组 G0 回归及 scaffold 全部通过。科学代码、配置和原实验产物未变化，未重新训练模型。结构化记录见 [privacy_rewrite_verification.json](../artifacts/data_manifest/privacy_rewrite_verification.json)。
