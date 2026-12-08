# Performance V3：源开发结果与P2审核结论

**DEVELOPMENT_FAILED / P2_REVIEW_PENDING / HOLDOUT_NOT_OPENED。** 五类V3是已见UCI/PAM的探索开发，不是USC独立评测，不与六类V1相减。

预注册提交`52b250aaa1d932823d664496046419de5fd0f817`先于模型代码与V3训练；配置SHA256 `14105d873a7fc5101b78802176e124c09ad7d2898032c8fe1a4fb0f9c289094c`始终不变。完整科学提交`7a48c19b6a720608576615efcf62c0563f7b557b`，72/72项20轮源训练运行成功，8个单轮smoke另存且不选型，全部运行/负结果均保留。

## 同一五类任务、本轮同环境强基线比较

表中是跨库开发验证Macro-F1，三种子均值±样本SD（%，ddof=1）；两库此前已经见过，不能声称新独立设备性能。

| 方法 | UCI单源→PAM验证 | PAM单源→UCI验证 | 双向平均 | 参数量 |
|---|---:|---:|---:|---:|
| b0_erm | 11.11 ± 4.03 | 6.34 ± 0.35 | 8.73 | 26053 |
| b0_sdmix | 20.45 ± 3.32 | 6.63 ± 0.75 | 13.54 | 26053 |
| r2_erm | 47.53 ± 3.13 | 54.69 ± 3.38 | 51.11 | 26053 |
| r2_sdmix | 46.50 ± 9.07 | 54.01 ± 4.40 | 50.26 | 26053 |
| hybrid_erm | 49.17 ± 2.09 | 55.20 ± 2.08 | 52.18 | 27253 |
| hybrid_sdmix | 46.52 ± 5.83 | 53.27 ± 0.81 | 49.90 | 27253 |
| hybrid_yaw_sdmix | 49.61 ± 5.14 | 55.57 ± 2.88 | 52.59 | 27253 |
| capacity_r2_erm | 50.58 ± 1.73 | 53.21 ± 1.69 | 51.89 | 27253 |

四个基线全部在V3同一科学提交/环境重训；容量匹配对照使用与hybrid相同的MLP、门控、残差、正则化和参数量，只替换为不变量输入。它不是挂空闲参数的对照，但不变辅助特征的平均平行运动在理想零均值残差下为零，这是信息内容限制。不能把增加1200参数（+4.61%）或换损失的作用直接归因于姿态信息。

## 自动预注册门禁

| 候选 | 对R2-ERM双向平均增益(pp) | 平均≥+2pp | 每方向≥−2pp | 每类召回≥20% | pooled源验证保留 | 每方向≥2/3种子不劣2pp |
|---|---:|---|---|---|---|---|
| hybrid_erm | +1.075 | FAIL | PASS | FAIL | PASS | PASS |
| hybrid_sdmix | -1.212 | FAIL | PASS | FAIL | PASS | FAIL |
| hybrid_yaw_sdmix | +1.482 | FAIL | PASS | FAIL | PASS | PASS |

**不建议解封。** 无合格候选，selected=null。按任务书D，不生成`configs/performance_v3/final.candidate.json`或`docs/performance_v3/holdout_protocol.md`；失败不是待补一个批准字段。不追加方法、角度、种子、训练轮数或降低召回门槛，P2至此停止。

## 静态/动态类别与种子失效

| 方法/方向 | walking召回 | upstairs召回 | downstairs召回 | sitting召回 | standing召回 |
|---|---:|---:|---:|---:|---:|
| r2_erm/uci_only | 56.301 | 48.446 | 78.895 | 97.680 | 0.000 |
| r2_erm/pam_only | 34.409 | 91.154 | 39.683 | 28.242 | 98.559 |
| r2_sdmix/uci_only | 44.106 | 60.734 | 77.909 | 97.436 | 0.092 |
| r2_sdmix/pam_only | 60.148 | 81.175 | 38.968 | 41.412 | 59.962 |
| hybrid_erm/uci_only | 61.382 | 49.859 | 78.698 | 97.924 | 0.000 |
| hybrid_erm/pam_only | 27.957 | 93.135 | 36.587 | 80.448 | 53.759 |
| hybrid_sdmix/uci_only | 43.801 | 59.322 | 79.684 | 97.558 | 0.092 |
| hybrid_sdmix/pam_only | 44.288 | 86.978 | 48.889 | 35.642 | 70.113 |
| hybrid_yaw_sdmix/uci_only | 55.894 | 57.062 | 75.937 | 97.314 | 1.102 |
| hybrid_yaw_sdmix/pam_only | 65.591 | 79.547 | 44.921 | 63.204 | 45.489 |
| capacity_r2_erm/uci_only | 64.634 | 53.672 | 77.515 | 97.680 | 0.000 |
| capacity_r2_erm/pam_only | 34.274 | 84.643 | 48.571 | 20.774 | 99.561 |

每类F1、precision、support、完整混淆矩阵、每用户指标、预测分布及每轮源验证均在逐run JSON，不能把总体均值掩盖的坐站失败删掉。合成测试证明模型保留了设备局部姿态差异，并不证明这种差异可跨腰/胸安装位置对齐；恒定等模长向量的旋转不变退化是数学限制。本次失败只否定这套固定设计和预算，不能证明所有双支路都无效，也未证明V1失效的唯一根因。

## 源验证、固定旋转压力与推理消融

| 方法 | pooled UCI F1 | pooled PAM F1 | UCI最差旋转F1 | PAM最差旋转F1 | UCI去姿态F1 | PAM去姿态F1 |
|---|---:|---:|---:|---:|---:|---:|
| b0_erm | 88.00 | 70.91 | 10.48 | 5.57 | N/A | N/A |
| b0_sdmix | 89.64 | 74.27 | 7.57 | 10.60 | N/A | N/A |
| r2_erm | 89.90 | 70.41 | 89.90 | 70.41 | N/A | N/A |
| r2_sdmix | 87.59 | 67.63 | 87.59 | 67.63 | N/A | N/A |
| hybrid_erm | 89.54 | 72.40 | 82.65 | 62.84 | 85.77 | 67.30 |
| hybrid_sdmix | 87.56 | 72.80 | 73.61 | 69.40 | 80.90 | 71.79 |
| hybrid_yaw_sdmix | 88.36 | 71.09 | 72.54 | 65.99 | 86.32 | 68.55 |
| capacity_r2_erm | 90.10 | 70.77 | 90.10 | 70.77 | 90.08 | 70.91 |

最差旋转先在每种子五个固定矩阵中取最小F1，再平均。no_posture/no_motion为同checkpoint推理特征消融，不是额外训练，不能冒充去分支重训效果；完整去运动及两方向消融/旋转类别指标都保留在逐run记录，不作模型选择。

pooled保留门禁按任务固定V2 B0-SDMix执行，并同时公开相对本轮B0的差；两种参考不得择优替换：

- hybrid_erm：相对冻结V2，uci_har -0.095pp, pamap2 -1.866pp；相对当轮B0，uci_har -0.095pp, pamap2 -1.866pp。
- hybrid_sdmix：相对冻结V2，uci_har -2.083pp, pamap2 -1.468pp；相对当轮B0，uci_har -2.083pp, pamap2 -1.468pp。
- hybrid_yaw_sdmix：相对冻结V2，uci_har -1.282pp, pamap2 -3.178pp；相对当轮B0，uci_har -1.282pp, pamap2 -3.178pp。

## 数值复现限制

V3部分基线与V2数值不同，36组对比中开发F1最大绝对差11.113pp；不能把跨版本差值当方法增益，也不能直接命名为纯随机波动。新V3物理入口先做C连续原始数组副本，冻结V2算子可接收非连续布局；算子数学定义相同，但float32归约结果不保证逐位相同。合成非连续向量探针测得R2最大绝对差2.9206276e−6；这是数值路径差异证据，不能据此证明它导致了全部模型分数差异，后续训练分叉未逐步因果隔离。原始源数组/标签/元数据/ZIP SHA均一致、V2源码未改。完整逐基线对比见`artifacts/performance_v3/dev/execution/numerical_audit.json`。所有V3候选主要门禁只对比本轮同实现R2-ERM，源保留另按冻结规则。

## 资源与版本

| 方法 | pooled训练/选择秒均值 | UCI变换+批推理μs/窗 | PAM变换+批推理μs/窗 |
|---|---:|---:|---:|
| b0_erm | 14.407 | 12.623 | 12.109 |
| b0_sdmix | 20.221 | 12.863 | 12.484 |
| r2_erm | 15.824 | 16.008 | 14.732 |
| r2_sdmix | 23.979 | 18.745 | 14.283 |
| hybrid_erm | 20.141 | 29.771 | 25.785 |
| hybrid_sdmix | 27.287 | 26.293 | 24.210 |
| hybrid_yaw_sdmix | 27.995 | 24.905 | 23.065 |
| capacity_r2_erm | 17.486 | 24.376 | 22.565 |
- uci_only总墙钟322.65s，exit_code=0；包含解析/训练/验证/压力/写出/散列，不是在线延迟。
- pam_only总墙钟234.99s，exit_code=0；包含解析/训练/验证/压力/写出/散列，不是在线延迟。
- pooled总墙钟578.63s，exit_code=0；包含解析/训练/验证/压力/写出/散列，不是在线延迟。

Windows CPU2线程，固定依赖完整归档；三模式顺序执行、未控制全部系统后台负载。CI Ubuntu/Python3.13.7只跑合成/静态与旧回归；本机Python3.13.3/torch2.8.0+cpu训练。源码、配置、数据、模型权重指纹和原始命令均保存；权重/真实信号不入Git。GPU与USC独立评测NOT RUN，许可仍待审；不修改G1/G2/G3/V2，不制作个人报告/PPT。

## 从仓库根复现（只允许已见源数据）

固定环境安装与已有源数据获取命令可沿用V2交接。V3全部命令如下，输出必须是新的忽略目录；原实验不可覆盖。Windows/PyCharm从仓库根执行，Linux同模块入口。

```text
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python -m pip install -r configs/models/requirements-b.txt
python -m unittest discover -s tests/performance_v3 -p 'test_*.py' -v
python -u -m src.performance_v3.train --mode pooled --smoke --output .tools/v3-replay/smoke
python -u -m src.performance_v3.train --mode uci_only --output .tools/v3-replay/formal/uci_only
python -u -m src.performance_v3.train --mode pam_only --output .tools/v3-replay/formal/pam_only
python -u -m src.performance_v3.train --mode pooled --output .tools/v3-replay/formal/pooled
python -m src.performance_v3.summarize --runs .tools/v3-replay/formal --output .tools/v3-replay/summary
```

运行前确认预注册配置SHA；完整矩阵须同一干净commit，失败保留日志并停止，重放不授权改本版规则或回选。USC无可执行授权入口，`deny_holdout`始终在任何目标I/O前拒绝。
