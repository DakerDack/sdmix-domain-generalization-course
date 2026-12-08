# Diagnostic V1 独立交接（待负责人审核）

本版按[独立预注册](preregistration.md)完成小规模匹配诊断，结果见[完整分析](results.md)。48个CNN完整fit、72个固定线性fit、2个单轮smoke；D3内验证资格失败，新增候选0次。未取得跨设备突破，不申请合并、USC解封或G4。

冻结配置SHA256：`9ca955eb1b1a65a1e99e0830cb80f1b9238a32cacb927a3cde33fa0ce3eac53c`。先行合同`4155746155a30b80d0695d53c41e59ef52f2016c`，探针运行`893d5ba015e7ab18bb791c6b0bd95153db1fb3b4`，48CNN和物理描述运行`11372be635560d213d549bc660ad9c35cd006a50`。其间只修正输出目录，探针不重复，完整失败日志在新证据目录，旧成果不变。

环境沿用固定CPU依赖`configs/models/requirements-b.txt`，本机Python3.13.3、torch2.8.0+cpu、CPU2线程，逐结果provenance包含包版本和源代码指纹。新克隆保持规范LF以核对配置SHA；既有Windows原生代码指纹与Git规范文本在本机逐文件核对。模型权重与配对信号仅在忽略目录，公开[独立SHA清单](../../../artifacts/performance_recovery/diagnostic_v1/evidence.sha256)包含结果、日志、线性系数、每类/每人统计，不包含原始信号或凭证。

已有本机PAM/UCI源数据和旧审核cache时无需下载。全新源数据获取沿用旧交接的隔离acquire_sources，禁止USC；不要运行会覆盖旧诊断缓存的命令。新版本数据重建入口：

```text
python -u -m src.performance_recovery.diagnostic_v1.data
```

该命令校验PAM原包SHA、共同有限九轴时间支持和每折类别覆盖，写新配对缓存和清单；不写G1/S1/S2。新重放缓存ZIP封装可能不同，需比对全部数组SHA和support/行索引，不用新清单覆盖本仓库证据；真实训练要求干净检出。首次生成的新机器如清单字节变化，先保留新清单至忽略目录并核对数组，恢复已冻结清单后才能运行，禁止绕过hash门禁。

最小路径先合成测试，再选择一个固定的真实smoke；输出目录必须全新：

```text
python -m unittest discover -s tests/performance_recovery -p test_diagnostic_v1.py -v
python -u -m src.performance_recovery.diagnostic_v1.train chest 0 erm 7 --smoke --output .tools/new-diagnostic-replay/smoke/erm
```

正式D1固定集合：source chest/wrist × fold0..3 × method erm/sdmix × seed7/17/27，共48个fit。20轮CNN参数26118，每折同配对训练行、共同训练尺度统计、相同随机流/更新数/模型选择规则。每个checkpoint在同一外层人的胸/腕/踝评估，额外评估位置不是额外训练，不将相同人的传感器当独立样本。

```text
python -u -m src.performance_recovery.diagnostic_v1.train chest 0 sdmix 7 --output .tools/new-diagnostic-replay/formal/chest/0/sdmix/7
python -u -m src.performance_recovery.diagnostic_v1.probes
python -u -m src.performance_recovery.diagnostic_v1.physics
python -m src.performance_recovery.diagnostic_v1.summarize --root .tools/new-diagnostic-replay/formal --probes .tools/recovery_diagnostic_v1/probes.json --output .tools/new-diagnostic-replay/summary.json
```

probes与physics写本版忽略工作区。重放前整体保留旧结果并使用新checkout/工作区，不覆盖本机原始研究记录；新重放结果单独归档、记录新Git与环境，不混入本轮。普通CI只运行合成和已归档小JSON核查，不执行上述真实命令。

门禁只看联合探针跨位置内验证；两个方向均未满足预注册BA/F1/坐站召回条件，本版没有候选配置或训练。不能在看到动态探针外层结果后改用另一个特征放行。匹配结果支持位置条件是重要影响因素，但无法单独归因轴向，线性探针失败不证明根本无信息。后续优先审核独立安装/身体参考是否可得，若可得再预注册固定校准对照，不能使用目标标签或无效orientation字段制造参考。

研究审核仍由负责人独立完成；所有历史冻结成果不变，GPU、USC、个人报告/PPT均NOT RUN。
