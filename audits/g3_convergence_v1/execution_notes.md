# 执行记录与复查入口

本轮只进行JSON/代码读取、指标复算和绘图，不导入项目训练模块，不读取传感器数组、加载模型或调用目标推理。

1. 当前分支与HEAD在 `protected_before.json` 记录；同时保存2,790个原有受跟踪文件与非忽略未跟踪文件的SHA256，最终逐一比对。原有未跟踪的 `docs/course_delivery_v7/speech.md` 保留不动。
2. 在查看末六轮数值前写入 `plan.json`，快照保存其SHA256。两个方向、九方法、三个种子全部纳入，不依据目标成绩选择子集。
3. 第一次使用Anaconda根环境绘图失败：Matplotlib与NumPy ABI不匹配，报 `AttributeError: _ARRAY_API not found` / `ImportError: numpy.core.multiarray failed to import`。指标CSV已在绘图前生成；没有改动模型环境或安装/降级依赖，改用本机已有的MindSpore环境内Matplotlib绘图（不导入MindSpore）。
4. 一条临时控制台统计命令读取中文快照时未指定UTF-8，触发 `UnicodeDecodeError: 'gbk' codec can't decode byte`；不影响已经生成的指标。正式脚本全部显式UTF-8。
5. 文件名检索过程中，部分旧 `.tools` 沙箱临时目录和旧CUDA包目录拒绝访问；没有绕过权限。它们不是正式G3规范证据路径。正式归档117个清单条目全部可读且哈希一致；规范checkpoint/log路径不存在。不能因此声称机器上任何位置均无权重备份，也不声称已验证权重实物。
6. 原始记录使用Python3.13.7与CPU torch2.8；本轮Python环境只影响离线解析与绘图，不是训练环境。Matplotlib是既有的标准绘图工具。全部真实逐轮数值未插值、未平滑；缺失验证损失保持缺失。

在仓库根目录复查（本机已有环境）：

```powershell
& 'D:/Anaconda3/envs/MindSpore/python.exe' -B audits/g3_convergence_v1/analyze.py
& 'D:/Anaconda3/envs/MindSpore/python.exe' -B audits/g3_convergence_v1/write_report.py
& 'D:/Anaconda3/envs/MindSpore/python.exe' -B audits/g3_convergence_v1/verify.py
```

`analyze.py`只重建本独立目录内的审计产物，不会训练。图像环境应具备兼容的Matplotlib/NumPy。报告和建议是本轮审计结论，不更改已冻结的G3解释；追加50/100/150轮均为NOT RUN，须用户另行批准。
