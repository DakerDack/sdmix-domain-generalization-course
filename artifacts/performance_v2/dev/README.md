# Performance V2 开发证据

**HOLDOUT_NOT_OPENED**。本目录只含已见源数据的五类探索开发与纯合成回归证据，不能与V1六类成绩直接比较，也不是USC-HAD结果。

- `p0/`：原始源ZIP重新校验、五类物理数组/标签/窗口元数据与分组SHA256、实际软件环境；无原始信号。
- `smoke_v1/`：科学提交`ce3670f93e3fc953821954688a312794174a113b`的真实双源九候选单轮结果；不用于选择。
- `logs/`：测试先RED后GREEN、既有G0/G1/G2/G3回归、真实源smoke与下载失败摘录。
- `formal_v1/`：同一干净科学提交 `e3b68fbbf42fa52838dec23f2cc0c7523011b3da` 的完整81项五类源开发结果，每个文件均有逐epoch、类别/用户/混淆矩阵/旋转压力/资源指标；不含信号或权重。
- `summary_v1/`：完整矩阵汇总、54行方法/数据集/模式表及事前资格判定。结论为 `DEVELOPMENT_FAILED`，没有选中创新候选。
- `execution/`：本机硬件、全部源训练命令、三模式墙钟和exit code。
- `ci/`：固定科学提交的实际 GitHub Actions 静态回归日志、artifact服务器SHA及运行链接。
- `evidence.sha256`：本目录除自身外所有文本文件的LF字节校验。

真实运行的checkpoint保留在仓库忽略目录 `.tools/performance-v2/runs/`，不公开提交。历史G1/G2/G3所有文件保持不变。9个smoke加81个正式开发运行全部保留，没有根据结果丢弃不利种子。

公开文本统一LF换行，`evidence.sha256`校验实际Git文件字节。汇总的`evidence`路径/哈希指向本机保留的原始run文件，Windows原始CRLF与公开LF文本的文件哈希不同；原数据数组、代码、配置及二进制checkpoint SHA不受归档换行影响。自动化验收同时校验公开LF清单，并通过逐run文本恢复原始CRLF核对原始run指纹，明确区分两种载体，不修改实验数值。
