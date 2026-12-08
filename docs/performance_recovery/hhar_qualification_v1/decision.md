# P-H0 V1 资格决定与交接

**决定：NO / `METADATA_CONTINUITY_NOT_QUALIFIED`；待负责人审核。** 这是本次事前规则下的协议资格结论，不是HHAR永久不可用或跨设备方法无效的结论。

| 项目 | 结果 |
|---|---|
| 读取前合同、投影器与测试已提交 | PASS：c9091f0；真实扫描e91fcbc |
| 官方原包与两主CSV指纹、CRC | PASS：官方ZIP777,127,275字节；两手机CSV到EOF并通过CRC |
| 9用户×4型号×六类型号级样本覆盖 | PASS：216/216，全部≥1000行 |
| 设备身份与完整实例覆盖 | 映射唯一/每型号全局2实例PASS；个体实例类覆盖415/432，17个缺失原样报告 |
| 同时跨受试者、整型号隔离设计 | 可设计：a–e/f–g/h–i与2/1/1型号分组，非对角隔离，尚非最终release |
| 当前预注册连续性门禁 | **FAIL：143/216，Nexus4为0/54** |
| 采样/时钟可规范处理已被证明 | 未建立；非递增原因、真实会话边界/跨设备时钟误差UNKNOWN，不以任选时标替换放行 |
| 佩戴区域 | 手机同腰袋有来源，精确安装角/纯硬件因果分离未核实 |
| 原生六类与旧课程可比 | 不可直接比：bike不是lying；只能独立辅助研究 |
| 信号有限性、单位数值、有效训练窗 | NOT INSPECTED，不冒充PASS |
| 新真实训练/预测/目标性能 | 0 / NOT RUN |
| H1、USC-HAD、G4 | 未授权；USC封存 |

完整依据见 [audit.md](audit.md)，[协议与预算草案](protocol_proposal.md)未获批，保持 inactive。首先建议审核时间索引的纯元数据复核，不能直接交给成员训练，也不建议独立目标解封。PR #8仍Draft/Open/Unmerged。

可独立核对的证据位于 [本版目录](../../../artifacts/performance_recovery/hhar_qualification_v1)，包括源/许可、访问前指纹、官方获取与CSV SHA、全部216单元/实例缺失/时钟聚合、两次元数据Actions、失败记录和SHA清单。完整元数据保留在Actions原artifact及本机忽略目录；小型公开摘要不删除失败单元。

复核入口（Python3.13.x；CI为3.13.7，本机为项目`.tools/b-env`；本阶段新程序使用标准库，无真实数据或训练）：

```text
python scripts/validate_scaffold.py
python -m unittest discover -s tests/performance_recovery -p test_hhar_metadata.py -v
```

读取公开 `Phones_accelerometer_metadata.json` 的counts/clocks和coverage全部216单元即可检查汇总；不能运行真实获取/投影命令来“验证”此结论，除非独立复核者明确执行同一已登记的metadata-only范围。最新本机G0框架、G0 4测试、研究33测试通过，其中HHAR11项；新包覆盖率92%。单测使用合成数据与已归档元数据，真实模型性能不在其验证范围。实际输出见 [verification.txt](../../../artifacts/performance_recovery/hhar_qualification_v1/verification.txt)。

Scientific Agent Skills流程引用已记录于sources_and_license.json，不当作HHAR实证或性能证据。旧G1/G2/G3/V2/V3、Recovery、Diagnostic V1与P-C0文件/失败结论全部保留。
