# 共享事实库与独立写作入口

正式交付在[../deliverables/](../deliverables/)，目录与哈希见[提交清单](../submission_manifest.md)。这些材料使用角色占位，尚不是三份已经本人独立确认的报告。

## 数值与图的唯一出处

|文件|内容与口径|原始证据|
|---|---|---|
|g3_main.csv|中文主表；总体窗口F1，三种子均值/样本SD，单位%|artifacts/results/g3_v1与summary/formal_summary.json，run47784913469|
|g3_per_class.csv|六类P/R/F1/support，保留原英文字段|原table_per_class.csv|
|g3_subjects.csv|逐用户固定三种子平均F1|原table_subjects.csv|
|g3_comparisons.csv|总体差与受试者等权bootstrap分列|原table_comparisons.csv，10,000次受试者重采样|
|g3_resources.csv|参数、权重字节、CPU训练秒数、批推理微秒|原table_resources.csv，批推理不含加载|
|g3_predictions.csv|逐类预测比例，诊断塌缩|原table_predictions.csv|
|exploratory_main.csv|新双向受试者等权F1与跨种子SD|artifacts/course_sprint/exploratory_summary.json|
|figure_sources.json|两张自制G3图的出处、原SHA、生成脚本|analysis/figures.py与原始首轮结果|

CNN正式54次训练、RF目标6条、CNN目标54条；新探索24训练、2smoke、24评价，不能把这些数相加后称独立测试人数。作者DSADS19类45通道Accuracy不与六类三轴F1直接比较。全部数字与失败结论都须保留，图形工作簿仅为展示舍入至0.0001百分点，原JSON全精度不变。

## 重算与生成

```text
python -m src.course_sprint.audit
python -m src.course_sprint.summarize
```

上述只读公开结果，不下载数据、不训练、不访问目标输入。报告/共享材料用`python -m src.course_sprint.materials`生成，需要python-docx；PPT用打包Node运行`src/course_sprint/presentation.mjs`，需要@oai/artifact-tool及对应校验脚本。默认探测Codex打包路径，也可设置CODEX_RUNTIME_DEPENDENCIES和CODEX_PRESENTATION_SKILL；不安装或改写依赖。输出是新制作版本，文档改版后需重新分页/视觉QA和更新SHA，不能把生成命令返回0当作视觉完成。原生成环境与应用版本见g4_audit。

## 个人报告与贡献

- [负责人完整基础稿](leader_report.md)：约6200中文字，实际DOCX为10页；需要本人独立修改、核实署名贡献并确认，不能由Codex代为签字。
- [A独立提纲与索引](independent_writing_A.md)：数据语义、血缘、分组和单位。本人独立完成完整正文。
- [C独立提纲与索引](independent_writing_C.md)：结果、统计、混淆与资源。本人独立完成完整正文。

三人均覆盖完整项目，仅个人重点不同。不存在三份全文复制换名。共享表图需注明“团队核验结果”，个人新分析注明作者与复现方法。原阶段C成员B对应此处C角色，不更改旧分工。

## 出处与许可

SDMix：Lu等，IMWUT2022，arXiv2206.06629；Microsoft robustlearn固定a9a986f源码MIT。UCI-HAR DOI10.24432/C54S4K，PAMAP2 DOI10.24432/C5NW2H，DSADS DOI10.24432/C5C59F，数据CC BY4.0。图为团队从自有实验指标生成，无第三方示意照片。教师原文仅持任务摘要，不分发内部PDF。Scientific Agent Skills（Kassis等，2026，DOI10.48550/arXiv.2609.00065）仅作为辅助科学审查流程来源，已列报告软件来源，不作为识别性能证据。未确认项目总开源许可证，不擅自新增授权。
