# 自动化核验与测试

G3 正式评测、论文主表与图级补全及最后一次训练预算对照均已完成。测试与真实实验运行是两类证据；测试通过不代表模型达到论文性能。

## 提交包离线复算

Python 3.12/3.13，仅需标准库，在源码根目录运行：

```bash
python -X utf8 -B delivery/verify_submission.py
```

它核验文件哈希，并调用既有结果复算脚本；不训练、不加载真实信号、不重新目标推理。

## 科学依赖环境中的合成测试

固定依赖为 `configs/models/requirements-b.txt`。Windows 中文路径下先设置统一编码，避免子进程 UTF-8 输出被 GBK 解码：

```powershell
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
python -B -m unittest discover -s tests/data -p 'test_*.py' -v
python -B -m unittest discover -s tests/algorithms -p 'test_*.py' -v
python -B -m unittest discover -s tests/analysis -p 'test_*.py' -v
python -B experiments/g3_replay_v2/test_replay.py
```

数据测试检查标签、记录边界、用户隔离、归一化和 RF；算法测试检查语义权重、梯度、消融和 G2 批准门禁；分析测试包含 FS1、TC1 及统计。训练整合测试仅更新临时合成样例模型。CUDA 不可用时跳过对应一致性测试。

G0 Git 忽略规则与模拟发布测试必须在真正的 Git 工作区运行，算法训练整合测试的 provenance 也需要 Git。确认 `git rev-parse --show-toplevel` 等于源码根目录后，再执行：

```bash
python -X utf8 -B -m unittest discover -s tests -p 'test_g0.py' -v
```

模拟发布测试不连接 GitHub，需要 PowerShell 和 Bash。源码 ZIP 不含 `.git`，不能直接用它检查 Git 忽略规则；先按[提交说明](../提交源码说明.md)选择离线核验或独立 Git 环境。

兼容工具的纯文件测试位于 `delivery/test_compatibility.py`；完整测试边界、资源和快照恢复方式见[提交源码说明](../提交源码说明.md)。
