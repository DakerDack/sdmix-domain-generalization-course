# Performance V3 源开发证据

**P2_REVIEW_PENDING / HOLDOUT_NOT_OPENED。** 本目录只包含已见UCI/PAM五类源开发和生成向量合成验收；不是USC独立目标结果，也不可与六类V1相减。

- 预注册先于模型/训练：`52b250aaa1d932823d664496046419de5fd0f817`，固定配置SHA256 `14105d873a7fc5101b78802176e124c09ad7d2898032c8fe1a4fb0f9c289094c`。
- `p0/`：重算源ZIP和物理数组/标签/用户分组/窗口元数据SHA，逐项与V2相同；无新目标数据。
- `smoke_v1/`：干净提交 `d22dd5d3fac55581dd2d2555f37ee22f5f2c939f` 的8项pooled一轮真实smoke，不用于选型。
- `logs/`：预期TDD RED、数学/隔离/旧版本回归、真实源训练日志；全部失败与负结果保留。
- `environment/`：实际固定依赖、Windows CPU硬件；本任务顺序跑训练，未控制全部系统后台负载。
- `evidence.sha256`：公开文本LF字节SHA；本机原始CRLF实验记录及二进制权重保留忽略目录，原始文件SHA与公开LF载体分开核验，不改数值。

原始数据、checkpoint、临时数组不进Git。完整72项V3矩阵将另行追加，旧V2/G1/G2/G3目录不改。只有完整门禁通过才创建待审final.candidate.json/holdout_protocol.md，失败时不生成。
