# 课程论文补全前审计 · 2026-12-23

基准 20b76b73fc7e093af0b27105f45166fbf50d4337，与远端 V7 一致。交付分支已有演讲稿和三组 26 页 Word/PDF 草稿，本地留存校验和。未运行报告导出，暂缓定稿。旧 [计划](../03_experiment_plan.md)、[题目矩阵](../01_assignment_requirements.md)、[G3 交接](../handoff_C.md)、[提交说明](../../reports/submission_manifest.md) 和本地 reports/final/FINAL_ACCEPTANCE_REPORT.md 保留历史时点，不据其推断教师更新。

## 要求核验

直接核对 references 中四件原件，SHA256 与[此前登记](../paper_reproduction/README.md)逐个相同。可见的最近通知为《课程通知.txt》，未见更新文本，无群内实时确认。以下为原文位置及执行口径。

|出处|要求|证据与缺口|
|---|---|---|
|指南 PDF 页 1、2、9|07 选两库，统一三轴与共同语义，分组，封存标签，ERM、Mixup、CORAL/DANN、SDMix，逐项语义及 margin 消融，跨库或位置，至少三个种子|[G3](../../artifacts/results/summary/table_main.csv) 双向 UCI-HAR 与 PAMAP2，九法含 CORAL、semantic_mixup、margin_mixup、A/B/AB，7/17/27，独立于论文表。已具备该项证据。负迁移及坐站失败保留|
|指南页 1–2|显式假设、对照与实质扩展，类别/域、混淆或误差、规模、耗时和资源、传统方法交叉验证方差、许可及复现条件|[类级](../../artifacts/results/summary/table_per_class.csv)、[资源](../../artifacts/results/summary/table_resources.csv)、[分组协议](../02_data_protocol.md)、[V7 对照](../paper_reproduction/replay_v7_results.md)。补预算不计创新。25/30/20/15/10 是建议分配，答辩和报告分值未获确认|
|通知 1、2|“复现原论文的所有实验结果”并尽可能接近，仍须拓展|指南 p9 称未找到代码，已核实微软公开实现，适用通知 1。作者入口实跑见下，全部复现尚未达成|
|通知 3、4、5 和模板撰写须知|团队答辩和 PPT，代码和结果图等可共享，成员独立文字与贡献负责，人工核查 AI 内容|三份均为角色草稿，待本人独立撰写和确认。保留一级标题、宋体层级，楷体小四与 Times New Roman，1.2 倍，前后各 0.25 行，摘要 300–500 字及 3–5 关键词。正文建议至少 18 页，项目按硬下限执行，排除封面摘要参考附录|
|通知 6、7|学号+姓名.zip 内 大报告.pdf、演讲PPT.pptx、项目源码 文件夹。模板的学号-姓名.pdf 另存|待增量更新、实解压和本人核名。暂定 2027-01-10 23:59，答辩安排、提交平台和日期须核群|

## 覆盖与可验证范围

对照本地 sdmix.pdf 共 19 页，p13 按顺序提取小数，457/457 项与[转录](../paper_reproduction/comparison.csv)相同，含标准误与汇总。61 项汇总不计新实验。原文未给种子编号。以本地三种子建 [648 行逐项索引](../../artifacts/course_fill/before.csv)，history_csv_lines 为 [历史实跑表](../../artifacts/course_fill/history.csv) 物理行号，full_acc 同序仅保留完整条目。得分为 0–1，原文为百分数。V1 全部 576 权重与 V2 可复用 12 权重逐一验 SHA，按矩阵重算指标。审计草稿曾误将 V3/V4 片段编号当方向，已对照 src/replay_v3.py:jobs 的五元组纠正，本地保留草稿。

|表|方向×方法|完整近似|仅 100 步|需适配|封存|
|---|---:|---:|---:|---:|---:|
|4 SHAR|4×9|4|28|4|0|
|4 DSADS|4×9|12|20|4|0|
|4 PAMAP2|4×9|4|28|4|0|
|4 USC-HAD|4×9|0|0|0|36|
|5 四库|4×8|0|0|0|32|
|6 DSADS|5×8|5|35|0|0|

本地配置可核验不等于原数组、原索引和所有超参可核验。作者等价完成 0 格。FULL_APPROX 仅表示有完整近似，SHORT_ONLY 为短程，PORT_REQUIRED 为需实现，HOLD 为封存。可直接执行的缺口及匹配对照见 [jobs](../../artifacts/course_fill/jobs.csv) 的 fit，reuse 仅复用匹配结果。外部信息限制对各组均成立。历史行按以下路径联查配置与源码。

|历史|入口及配置（相对 src、configs）|口径|
|---|---|---|
|A 36|performance_recovery/author.py、performance_recovery/plan.v1.json|DSADS 4×3×3，8551 步，原加载器随机源划分，观察过目标轨迹。现行对照按时间段切分|
|V1 576|paper_v1.py、paper_v1.json|含 paired/unpaired 和短程图 9/10，排除 smoke|
|V2 75|full_v2.py、paper_full_v2.json|仅 person/budget_only 与补全的原 V1 算法、划分和验证间隔完全匹配|
|V3 363 与 V4 15|replay_v3.py、paper_replay_v3.json 及 [V4 公式](../paper_reproduction/radius_v4_plan.md)|240 次只选源验证，123 次计分，另 15 次公式对照。块与目标独立编码|
|V5 9、V6 15+18、V7 9|replay_v5.py、replay_v6.py、replay_v7.py，同名 JSON 及 replay_v7_controls.json|V6 A 同人重叠只作历史，V5、V6 B 和 V7 内层验证不填表 6。固定回放、梯度检查和中断不作额外训练统计，见 [V7](../paper_reproduction/replay_v7_results.md)|

[图级索引](../../artifacts/course_fill/figures.csv) 经 job_ids 关联任务、参数、数据清单和种子。图中 123 个值来自 PDF 近似读数，另列 5 个矩阵和可视化面板。表 1–3、图 1–4 为资源、设置、波形、玩具示意和架构，详见[逐图审计](../paper_reproduction/README.md)，原始片段和模拟条件未披露。图 5a 由组 0 三种子矩阵算宏 P/R/F1，5b 封存。图 6a/b 组 0 混淆，6c 组 0 简单模型，7 组 3 的 Mixup 与完整法，已有 scripts/paper_embeddings.py 的短程示意，固定种子 7，不能还原原 t-SNE 随机状态。图 8 a/b/c/f 九法中四项，d/e 封存。图 9a–c 未标明方向，按 V1 组 0 固定其余项，9d 四向均值。图 10 同分布单列。无公开附录可补索引。

## 边界和预注册

[微软快照与公开探测](../../artifacts/replay_v7/sources.json)、[差异审计](../paper_reproduction/replay_v7_audit.md)及[缓存原包核验](../../artifacts/paper_full_v2/audit.json)已查。两个官方 NPY 当日 HTTP 409，本地同名文件为 UCI 重建。公开树无生成索引，DDLearn 不能证明相同。无需联系作者。USC-HAD 封存为独立评测，复制同一公开队列会暴露相同人员记录，未找到可证明不重叠且符合表 2 的替代队列。表 5 每一方向都使用它，禁止下载、读入、训练或计分。仅用本地 V2 缓存的已开放论文基准，不调用 V6 B 或 G3。固定 [配置](../../configs/course_fill.json)，不得从目标回调任何因素。

- SHAR 用户 1、2、3、5，按类留末试验，以 paper_v1.domains 实际逻辑为准，纠正旧文“自然顺序 80%”。DSADS 跨人连续两人组，训练 1–48，验证 49–60，留出两人全段。PAMAP2 Protocol 101–102、103–104、105–106、107–109，按连续段先切再开窗，200/100，27 通道。位置按记录段 1–32/33–40/41–60，排除同步泄漏，同人五向不代表独立用户，位置号依 UCI。图 10 余下 48 段按 5/12/24/48 取整，训练再留约 20% 验证。
- 论文 p11–12 及作者 train.py，150 轮，最小源训练量 m，更新 floor(150m/32)+1，Adam .01，衰减 .0005，按域每步 32。继承 V1 方法超参、训练源通道统计、每类前 64 样本估计半径及固定 Beta。跨人 DSADS 和图 9 每 20 步，其余每 100 步刷新半径并检查，末步必查，源域等权准确率首次最高。其他方法和选点同条件。按块全部训练并锁定后才评测，保留矩阵、召回、准确率、全标签宏 F1 和 BA，零支持记零并披露。种子样本 SD 与论文 SE 分列。图 9 只复核论文固定点，不选优。
- 优先 SHAR 108 次 95,445 步，DSADS 跨人 96 次 820,896 步加复用 12，PAMAP2 108 次 1,130,112 步，位置 135 次 3,078,135 步。图 9 另 51 次 436,101 步，图 10 另 36 次 113,841 步。共新增上限 534 次 5,674,530 步。按旧 CPU 每步 15–40 ms、4–5 并发约 5–16 小时，权重约 0.5 GB，留 3 GB。逐块核验，非有限、哈希或隔离失败停查，保留现场。先跑首条全程核验。GILE 原代码目标选点冲突（p14 脚注 4），另核本地源码、替代协议、单测和成本后决定，禁止按原目标选点。
- 复核入口为 python scripts/audit_course_fill.py，需本地历史权重及缓存，输出目录已有同名文件会拒绝写入。补全运行入口另见交接。
