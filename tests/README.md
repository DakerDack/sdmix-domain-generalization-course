# 自动化测试状态

目前提供 `scripts/validate_scaffold.py` 检查文档、候选配置、SHA256 和本地 Markdown 链接；`python -m unittest discover -s tests -p 'test_g0.py' -v` 检查 G0 校验、忽略规则和发布脚本。发布测试使用模拟 GitHub 命令，不连接或修改 GitHub；需要 PowerShell 与 Bash（Windows 可使用 Git for Windows 自带 Bash）。**这些不是数据或模型测试**。

阶段 A 已提供 20 项防泄漏、元数据、标签、预处理与 RF 测试，在固定科学依赖的 Python 3.13 环境运行 `python -m unittest discover -s tests/data -p 'test_*.py' -v`。独立真实数据/RF 复现记录见 [G1 验收](../docs/g1_acceptance.md)。阶段 B 的模型梯度、语义权重、margin、配对、消融、源训练整合与合成目标推理测试位于 `tests/algorithms/`，命令为 `python -m unittest discover -s tests/algorithms -p 'test_*.py' -v`；真实运行与硬件跳过项见 [B 交接](../docs/handoff_B.md)。阶段 C 的真实目标评测和正式图表仍待执行。
