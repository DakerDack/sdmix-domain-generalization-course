# P-H0.1 V1 独立交接

**NO / TEMPORAL_RECONSTRUCTION_UNVERIFIED**。审计完成，未获准进入信号或性能实验。详见[结果与限制](results.md)、[事前合同](preregistration.md)和[机器总结](../../../artifacts/performance_recovery/hhar_temporal_v1/summary.json)。

先行计划00c34b2，实际只读分析68437d2；两输入SHA在配置中，所有新输出只属于hhar_temporal_v1。旧P-H0 143/216、17实例缺类与NO未改。已分别报告全部216旧状态与216新NOT_EVALUABLE，认证合法时长/容量为null。候选不成立，重建/模型/probe/smoke均0；不重传原包、不重读CSV、不访问USC。

最小无真实数据复核：

```text
python -m unittest discover -s tests/performance_recovery -p test_hhar_temporal.py -v
python scripts/validate_scaffold.py
```

单测包含“重复/倒序的内部Index可产生相同旧摘要”的反例、跨设备交错控制、SHA门禁、原216复算与未知资格处理。CI只合成及归档证据检查，不读取本机真实JSON、不触发任何数据/模型任务。Python3.13.x标准库即可运行本版分析；覆盖率工具仅用于测试。

最新本机验证：G0框架PASS，G0 4项、研究40项（含本版7项）PASS，新模块覆盖率91%。旧Diagnostic V1 239条、P-C0 12条、P-H0 31条SHA全部不变，工作流也未修改。实际输出见 [verification.txt](../../../artifacts/performance_recovery/hhar_temporal_v1/verification.txt)；新文件校验见 [evidence.sha256](../../../artifacts/performance_recovery/hhar_temporal_v1/evidence.sha256)。这些测试不证明未知物理会话或模型性能。

归档失败也已保留：提交1737972的Linux CI发现原Windows CRLF输出与Git LF文件的SHA不一致，见[完整失败日志](../../../artifacts/performance_recovery/hhar_temporal_v1/ci_failure_48096968516.txt)及[原因记录](../../../artifacts/performance_recovery/hhar_temporal_v1/failures_and_limits.json)。修复仅将公开JSON规范为UTF-8 LF并重算公开文件指纹；原始运行字节与SHA另存于candidate_decision，不改任何JSON科学值，也不重新扫描数据。独立重放若输出CRLF，公开归档时仅替换`\r\n`为`\n`；先核原运行SHA，再核规范化后的公开SHA，两个口径不得混用。最终CI状态以PR最新提交为准。

独立复核者如已有两份合法metadata，可在干净checkout、全新输出目录上执行：

```text
python -u -m src.performance_recovery.hhar_temporal_v1.audit --plan-commit 00c34b2394b67d86737a4dbc0c2bfe555660a54c --output .tools/independent_hhar_temporal_replay
```

该命令仅访问配置指定的既有JSON，不含CSV或下载入口，严格匹配SHA；拒绝覆盖已有输出。重放elapsed/head等provenance会不同，科学计数与所有旧单元应一致；不得覆盖本仓库原证据。研究者已见全部类别和时间元数据，未来独立性只能称信号与性能未见。

若参考仍不可得，本版停止条件已经满足，不再试任意排序或生成虚构训练合同。下一步最多一个metadata-only必要证据动作见results.md，需单独审核。原a–e/f–g/h–i、2/1/1型号划分继续保留；即使将来可重建，也须另审训练/验证侧信号质量并继续封存评价信号，ERM/SDMix六fit+二smoke仍NOT_AUTHORIZED。
