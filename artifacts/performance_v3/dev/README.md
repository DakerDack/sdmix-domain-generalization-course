# Performance V3 源开发证据

**P2_REVIEW_PENDING / HOLDOUT_NOT_OPENED。** 本目录只包含已见UCI/PAM五类源开发和生成向量合成验收；不是USC独立目标结果，也不可与六类V1相减。

- 预注册先于模型/训练：`52b250aaa1d932823d664496046419de5fd0f817`，固定配置SHA256 `14105d873a7fc5101b78802176e124c09ad7d2898032c8fe1a4fb0f9c289094c`。
- `p0/`：重算源ZIP和物理数组/标签/用户分组/窗口元数据SHA，逐项与V2相同；无新目标数据。
- `smoke_v1/`：干净提交 `d22dd5d3fac55581dd2d2555f37ee22f5f2c939f` 的8项pooled一轮真实smoke，不用于选型。
- `logs/`：预期TDD RED、数学/隔离/旧版本回归、真实源训练日志；全部失败与负结果保留。
- `environment/`：实际固定依赖、Windows CPU硬件；本任务顺序跑训练，未控制全部系统后台负载。
- `formal_v1/`：同一干净科学提交`7a48c19b6a720608576615efcf62c0563f7b557b`的完整72项20轮真实源开发；每类/用户/混淆矩阵/逐轮指标/旋转压力/融合消融/资源均保留。
- `summary_v1/`：48行方法×模式×验证库汇总、完整门禁审计；`DEVELOPMENT_FAILED`、selected=null，不产生目标待审合同。
- `execution/`：实际命令/退出码/墙钟及36组本轮与V2基线数值差分、合成内存布局审计；不是目标数据，也不是调参。
- `ci/`：科学提交已通过的静态/合成回归日志及artifact服务器SHA。
- `evidence.sha256`：公开文本LF字节SHA；本机原始CRLF实验记录及二进制权重保留忽略目录，原始文件SHA与公开LF载体分开核验，不改数值。

原始数据、checkpoint、临时数组不进Git。8个smoke与72项V3完整矩阵均保留，旧V2/G1/G2/G3目录不改。只有完整门禁通过才创建待审final.candidate.json/holdout_protocol.md，本次失败，未生成。原始Windows CRLF逐run文件的SHA保存在汇总evidence中；公开LF文件有独立SHA清单，自动测试通过恢复CRLF核验原始载体，不更改实验数值。
