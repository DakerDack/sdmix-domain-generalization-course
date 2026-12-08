# Performance V2 运行进度

## 当前结论（2026-12-08）

**P0完成；P1完整81项源开发完成；P2失败方案封存待审核。DEVELOPMENT_FAILED / P2_NOT_APPROVABLE / HOLDOUT_NOT_OPENED。** 没有候选满足全部事前条件，禁止解封USC；本次在P2停止，不追加调参、不做报告/PPT。完整指标与每类失败见 [results.md](results.md)，合同见 [preregistered_protocol.md](preregistered_protocol.md)；先前条目为执行历史，不代表当前仍待运行。

## 执行历史

- 分支基点：`32dfdc5681afb59091f206190c1c675c9aa7b54d`，父 main `818948c5ce45fca636d2cc12695978a13559e5f7`。
- 用户授权：P0/P1 自主源域研究，P2 交付审核方案后停止。状态 **HOLDOUT_NOT_OPENED**。
- 已完整阅读任务书、项目章程、数据/实验/验收协议、G2/C 交接与原数据/训练实现；README 历史状态落后于后续交接记录，本研究不改冻结历史文件。
- P0 静态审计和完整开发矩阵已固定于 `audit.md` 与开发配置；模型/参数/选择规则在真实 V2 训练之前登记。
- 本地 Git HTTPS 连接重置；已有认证 GitHub Git Database API 精确导入签名对象并验证 SHA 后同步成功。只修忽略目录中的传输辅助脚本；没有改写历史。安装固定 CPU 依赖，源数据下载记录存忽略目录；没有读取 USC 数据。
- 后续：合成数学/隔离单测、真实源数据清单、1 epoch smoke、81 次全源开发、固定选择与 P2 审核包。尚未运行项不得解释为通过。
- P0 事前协议已提交 `2f9a5f4424a97c4b2325bc5a5df48a0818fd06a1` 并精确快进推送。
- 先运行新增测试得到两次预期 RED（模块尚未实现，完整原始输出留存），再实现：11 项物理/数据/九候选合成训练测试全部 PASS；新增代码覆盖率 81%，物理模块 100%。R1 参数实际核对为 26,485，其余 26,053。
- Windows 沙箱首次 G0 临时目录写入出现 WinError 5；正常权限重跑原有 G0 四组测试全部 PASS，未修改既有测试。此为执行环境问题，不是模型试验失败。
- UCI 官方源归档 SHA 与 G1 一致；PAMAP2 下载仍在进行。真实训练尚未开始，不从合成随机数据 F1 得出性能结论。
- 2026-12-08 续跑：PAMAP2 已重试下载成功（首轮 curl 900 s 超时，收到 567,465,829 字节；失败不删除），正在生成完整 P0 五类清单。
- 新增汇总与解封门禁先 RED 后实现；17 项 V2 合成测试 PASS，覆盖率 84%。未来一次性评测用生成的高斯向量/随机权重/模拟批准测试通过，**不是 USC-HAD 实验**。真实合同仍未批准，当前门禁拒绝所有目标 I/O。
- 上次申请运行合成测试时，自动审批服务因 usage limit 未能完成审核，命令未执行；本次续跑授权后正常执行验证。未通过其他方式绕过审批。
- P0 真实两库五类清单已完成：UCI train/val 5,945/2,410窗，PAM 4,371/1,369窗；源ZIP重算SHA均与G1相同，完整用户/类别/记录及数组SHA封存。
- 固定科学实现提交 `ce3670f93e3fc953821954688a312794174a113b` 上的9候选真实pooled一轮smoke全部PASS、working_tree_dirty=false；每项约0.76–2.18秒训练/选择，指标只用于流程核对，不作候选选择。
- P2 静态合同预案已编写；尚未填入完整三种子选择或声称冻结获批。接下来在同一干净提交执行81项固定矩阵，不在运行中变更科学配置。
- 完整固定源开发：科学提交 `e3b68fbbf42fa52838dec23f2cc0c7523011b3da`，81/81 PASS、全部working_tree_dirty=false、所有run使用相同实现/开发配置。9个单轮smoke另存，不参与选择。三模式顺序运行总墙钟约21.44分钟。
- B0-SDMix五类双向跨库开发F1为20.45±3.32% / 6.63±0.75%；R2为46.50±9.07% / 52.08±7.00%，R3为44.90±5.37% / 45.59±4.03%。这是已见两库探索开发，不是USC独立成绩，也不与六类V1相减。
- R2前向standing平均召回0.092%，R3反向sitting为1.901%，均低于登记的5%；pooled每库源验证保留条件也失败。R1开发收益不稳定/负向。按事前规则selected=null，未放宽门槛、换种子或隐去负结果。
- P2候选合同SHA256 `67578df45418b188f99d6d40ffc55a71c20bedaff181a4075989e8bcf4630165`，状态FROZEN_FOR_REVIEW/P2_REVIEW_PENDING、development_qualified=false、许可UNKNOWN。本次停止，待负责人审核失败记录与后续研究授权；不允许据此启动P3。
- 固定科学提交PR CI [47982603806](https://github.com/DakerDack/sdmix-domain-generalization-course/actions/runs/47982603806) success，完整合成回归日志及artifact SHA已公开封存。最终交付提交的CI将在推送后独立核验。
- 最终本地验收19项V2测试全部PASS，新增代码覆盖率84%。新增真实封存检查重算81项完整矩阵、模型权重引用、代码/配置/数据SHA、公开LF文件与本机原始CRLF文件指纹，并针对实际`final.candidate.json`验证任何目标/checkpoint读取前拒绝。
- 完整P2交付提交`1fe6f2d0566970e09d50503c237c717e18941775`已推送，PR [V2 CI 47986078094](https://github.com/DakerDack/sdmix-domain-generalization-course/actions/runs/47986078094)与[G0 47986078288](https://github.com/DakerDack/sdmix-domain-generalization-course/actions/runs/47986078288)均success；后续文档收尾不改变科学代码、配置、实验、选型判定或合同SHA。
