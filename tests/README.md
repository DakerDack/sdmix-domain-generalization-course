# 自动化测试状态

目前提供 `scripts/validate_scaffold.py` 检查文档、候选配置、SHA256 和本地 Markdown 链接；`python -m unittest discover -s tests -p 'test_g0.py' -v` 检查 G0 校验、忽略规则和发布脚本。发布测试使用模拟 GitHub 命令，不连接或修改 GitHub；需要 PowerShell 与 Bash（Windows 可使用 Git for Windows 自带 Bash）。**这些不是数据或模型测试**。

阶段 A 增加防泄漏、元数据、标签和预处理单测；阶段 B 增加模型前反向传播、语义权重、loss 和消融单测；阶段 C 生成可复现结果图表。
