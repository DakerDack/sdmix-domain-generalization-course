# Performance Recovery 真实证据

任务Issue #7，独立PR #8。A/B/S2分别记录，不与旧跨库正式结果混算。

- A_formal_v1/env0..3：36完整作者/对照训练、3smoke的完整轻量结果与日志。原始artifact ZIP/权重在本机忽略目录；服务器digest与39模型SHA已核验。
- B_formal_v1：147次20轮六类分组源实验，B_smoke_v1为7单轮smoke。
- S2_formal_v1：144次20虚拟轮真实位置源实验，S2_smoke_v1为4单轮smoke；两选择规则的288权重SHA已核验。
- *_summary.json为可重算汇总，*_integrity.json为实际预算/选择/权重/数据隔离核查。全部失败保留于failures、acquisition_failures.json。
- numeric_replay.json为固定source seed7三步第一处分叉重放，不是整轮分数漂移的因果证明。
- evidence.sha256索引全部实际公开文件，规范LF；内部逐run原始SHA指向原生实验字节（Windows result/history可为CRLF）。公开LF指纹以本清单为准，不能把原生SHA当作Git blob SHA。

无原始信号、模型权重、第三方源码、个人凭证；USC-HAD HOLDOUT_NOT_OPENED。普通CI只做静态/合成和已归档小结果核查，不加载真实数据或训练。科学门禁失败不等于程序失败，也不能用CI通过冒充性能突破。
