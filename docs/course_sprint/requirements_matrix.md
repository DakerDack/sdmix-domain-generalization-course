# 课程07最终交付证据矩阵

执行总线：[Issue #9](https://github.com/DakerDack/sdmix-domain-generalization-course/issues/9)。核对日期2026-12-09，研究起点708ac2a，正式G3为main@818948c。本文是本轮唯一课程核对清单；DONE指交付事实，不指性能达标或教师给分。A→B→C→D为本轮步骤，不替换原三人串行职责。

教师依据为仓库的[任务摘要](../01_assignment_requirements.md)、[质量门禁](../05_quality_gates.md)、[报告要求](../07_reports_and_presentation.md)。本机项目没有教师原始PDF或最新通知；精确原文、截止日期、模板仍待负责人核对，不能声称本次直接核验了原PDF。用户同意先采用角色占位，个人信息后补。

| 权重 | 要求 | A阶段状态 | 可核验路径或运行证据 | 真实缺口与收束动作 |
|---|---|---|---|---|
|25%核心|指定五库中至少两个、共同三轴六类|DONE|configs/data/stage_a.v1.json；configs/protocol.v1.json；artifacts/results/g3_v1/；正式run47784913469|UCI-HAR/PAMAP2已满足，不把HHAR当替代|
|25%核心|运行原作者代码及至少一基线|PARTIAL|src/performance_recovery/author.py；artifacts/performance_recovery/A_formal_v1/；docs/performance_recovery/results_S1.md；run48026207971|36次作者结构基准已真实运行；原NPY归一化/排序parity UNKNOWN，B0定点补证后停止|
|25%核心|ERM/Mixup/SDMix/CORAL统一接口|DONE|src/training/run.py；src/algorithms/；configs/experiments/stage_b_final.v2.approved.json；artifacts/results/g3_v1/|54次CNN训练、RF源CV与60目标评测；低分是科学短板，不是未执行|
|30%扩展|具体机制、数学描述和代码|DONE|docs/method_spec.md；src/algorithms/sdmix.py中的class_radii/pair_indices；docs/handoff_B.md|A稳健半径/B域类配对已实现，不把新增模型当必需|
|30%扩展|组件与扩展消融|DONE|artifacts/results/summary/table_main.csv；artifacts/figures/fig8_target_ablation.png；configs/experiments/stage_b_final.v2.approved.json|A/B/AB目标收益失败，必须如实说明|
|30%扩展|可靠目标收益与科学解释|PARTIAL|docs/results_report.md；docs/performance_recovery/diagnostic_v1/results.md；artifacts/performance_recovery/diagnostic_v1/|G3严重负迁移；受控诊断支持位置相关差异，未证明仅旋转因果；B1只作一次资格判断及有界补强|
|20%评测|双向、分组、防重叠泄漏|DONE|docs/02_data_protocol.md；tests/data/；analysis/integrity.py；artifacts/results/summary/target_manifest_*.json|保留原G3，已见目标不能再次声称盲测|
|20%评测|三种子与CV波动|DONE|artifacts/results/g3_v1/；artifacts/baselines/stage_a_rf_v1/；种子7/17/27|n=3只能描述固定种子稳定性|
|20%评测|类别/用户/域、混淆、效率|DONE|artifacts/results/summary/table_per_class.csv、table_subjects.csv、table_resources.csv；artifacts/figures/fig5_target_confusion_matrices.png|明确CPU批量推理不等于部署延迟，GPU NOT_RUN|
|20%评测|统计单位与区间解释|DONE|analysis/statistics.py；artifacts/results/summary/table_comparisons.csv|受试者等权bootstrap与总体窗F1分开；不是新种子/总体分数CI|
|15%复现|数据/代码/配置/日志/依赖指纹|DONE|artifacts/results/g3_v1/evidence.sha256；artifacts/performance_recovery/evidence.sha256；configs/models/requirements-b.txt；docs/privacy_rewrite.md|C阶段只读重算重点结论与所有相关归档指纹|
|15%复现|独立数值复现与失败保留|PARTIAL|docs/handoff_C.md；docs/performance_recovery/diagnosis.md；docs/performance_recovery/hhar_temporal_v1/handoff.md|UCI重跑1.71pp、G3反向最高4.08pp及V2/V3漂移需保留；不宣称完全解决|
|15%复现|许可、来源与公开隐私|PARTIAL|docs/08_references.md；docs/privacy_rewrite.md；.gitignore|D阶段统一出处、角色署名、文件清单；不公开数据/权重/教师PDF/个人身份|
|10%交付|10–12页团队正式PPTX、8–10分钟稿、4–6分钟问答|MISSING|reports/目前仅README.md|D阶段必须实际生成并渲染审核，计划不算成品|
|10%交付|三人各自约6000字/10页完整报告|MISSING|docs/07_reports_and_presentation.md|负责人可编辑完整初稿；A/C独立提纲+证据索引，本人独立正文与确认待办|
|10%交付|共享核验材料、复现图表入口、提交清单|MISSING|Issue #9阶段D|生成reports/shared/、submission_manifest.md、g4_audit.md；人类独立确认与教师最终提交流程不自批|

## 阶段门禁

- A：矩阵一次性完成；读取依据与未知项明确。状态DONE。
- B：B0定点核验并接受无法获取NPY的UNKNOWN；B1先资格审计，合格才先独立提交协议再训练，上限24基线+6扩展、最多2smoke，任何失败不得扩搜索。
- C：B结束立即固定结论，独立重算JSON，区分正式G3、作者重建、事后补充；不得为追分无限研究。
- D：实际文稿/PPTX/讲稿/问答、视觉QA、SHA清单；三人报告独立完成与负责人最终验收未满足前，G4不能标PASS。

角色：负责人负责核心方法/B0/B1/统稿，A负责数据血缘，C负责结果统计与讲解（原阶段C执行者在旧文档称成员B，系同一角色；不改变历史分工）。HHAR暂停；PR #8不自动合并；USC-HAD继续封存。

## 冲刺完成后的增量核对

|要求|当前状态|新增实证或剩余工作|
|---|---|---|
|A一次性证据矩阵|DONE|本表及既有项目摘要；教师原文/最新通知仍待负责人确认|
|B0作者一致性补证|DONE，parity UNKNOWN|author_parity.md；source_audit.json；官方NPY409后按预算停止|
|B1资格与有限训练|DONE，稳健收益FAILED|8e870e0先冻结；c215a8a执行24fit/2smoke；bounded_results.md；无新增扩展或无限搜索|
|C最终科学核验|DONE|final_scientific_audit.md；1635旧SHA及G3/新矩阵/位置诊断重算|
|共享核验表、图、出处与复现入口|DONE|reports/shared/README.md及CSV/figure_sources.json；audit/summarize/materials/presentation入口|
|团队12页PPTX、逐页稿、问答|DONE制作，待真人排练|reports/deliverables/SDMix团队正式汇报.pptx及PDF；9分钟稿、4–6分钟问答；逐页渲染QA完成|
|负责人完整约6000字/10页报告|PARTIAL|已生成约6200中文字DOCX及10页Word PDF；需本人独立修改、贡献与署名确认|
|A/C完整个人报告|MISSING正文，提纲DONE|两份独立提纲和证据索引已交付，由本人独立撰写约6000字并确认|
|最终提交清单与文件指纹|DONE|reports/submission_manifest.md、g4_audit.md、submission_files.sha256；提交后的CI以PR10最新head核验|
|三人身份、独立性声明、正式提交|PARTIAL待人|用户同意先占位；教师模板/截止、本人确认与负责人最终验收不能自批|

因此A/B/C和D的可自动执行材料制作已经收束；**G4最终状态仍PENDING_HUMAN_AUTHORSHIP_AND_APPROVAL**，不能以技术完整性代替个人独立提交。
