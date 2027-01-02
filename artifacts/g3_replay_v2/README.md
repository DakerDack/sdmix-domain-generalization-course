# G3 Replay V2 公开证据

24次完整50轮CPU训练，ERM/SDMix、双向、7/17/27、恒定/StepLR配对。事前方案和源验证选点固定；目标仅在全部模型冻结后统一计分，属于已观察目标上的探索性验证。

先看[报告整理说明](../../docs/course_delivery_v7/replay_v2_results.md)、[完整审计](audit.md)与[24项汇总](summary.csv)。[逐轮指标](metrics.csv)包含1,200条真实记录，[配对差](paired.csv)和[聚合表](aggregate.csv)保留三种子全部结果。其他结果与[失败说明](engineering_notes.md)均保留。

本目录是本机完整实验的公开子集：不含原始传感器数组、NPZ或模型权重。1,200份逐轮权重及144个选点别名的指纹在[权重清单](checkpoint_manifest.csv)、[计分前冻结](evaluation_freeze.json)与[本机全档案清单](local_archive.sha256)中，本机权重与RNG/Adam状态已经逐一验收，见[验收记录](verification_final.json)。完整本机目录为experiments/g3_replay_v2，不能把公开子集误认作包含权重的完整备份。

[公开映射](publication_map.json)注明原文件SHA与公开文件SHA。训练日志和指标逐字节保留；运行事件及失败栈只遮蔽本机路径，原件本地保留，没有改动实验数值。[PUBLIC.sha256](PUBLIC.sha256)仅校验公开文件，local_archive.sha256含未公开权重，不能在公开子集要求它们存在。

冻结的训练入口、测试及计划见[Replay V2代码](../../experiments/g3_replay_v2/replay.py)。代码仅供查证，本轮已经停止，不要从旧入口自动启动训练或重复目标计分。

在源码根目录执行以下离线复算，不需要Torch、原始数据或模型，也不重新评测：

```bash
python -B scripts/verify_g3_replay_v2_public.py
```

原G3的正式结果保持不变；这批结果不更新或替换历史G3。来源是同一冻结G1数据；目标NPZ的4个ZIP操作系统标志字节差异已确认为纯容器差异，见[target_container_diagnosis.json](target_container_diagnosis.json)和[诊断入口](../../experiments/g3_replay_v2/diagnose_container.py)。

冻结计划额外记录了未参与本轮的历史研究代码。实际Git快照核查发现其中2个文件的本机CRLF与Git LF不同；[逐文件兼容表](source_checkout_compatibility.json)保存两种SHA并证明只差换行。公开核验只对该非G3运行文件接受这项已固定转换；G3实际代码、配置及新训练入口仍要求原SHA精确匹配。没有修改历史源码或冻结计划。
