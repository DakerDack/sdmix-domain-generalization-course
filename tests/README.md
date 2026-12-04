# 自动化测试状态

目前提供 `scripts/validate_scaffold.py` 检查文档、候选配置、SHA256 和本地 Markdown 链接；`python -m unittest discover -s tests -p 'test_g0.py' -v` 检查 G0 校验、忽略规则和发布脚本。发布测试使用模拟 GitHub 命令，不连接或修改 GitHub；需要 PowerShell 与 Bash（Windows 可使用 Git for Windows 自带 Bash）。**这些不是数据或模型测试**。

阶段 A 已提供 20 项防泄漏、元数据、标签、预处理与 RF 测试，在固定科学依赖的 Python 3.13 环境运行 `python -m unittest discover -s tests/data -p 'test_*.py' -v`。独立真实数据/RF 复现记录见 `docs/g1_acceptance.md`。阶段 B 的模型前反向传播、语义权重、loss 和消融测试，以及阶段 C 的正式图表仍待执行。
