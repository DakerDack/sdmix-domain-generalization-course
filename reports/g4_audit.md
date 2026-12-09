# G4材料验收记录

结论：**可审阅交付物已实际生成；G4最终验收PENDING_HUMAN_AUTHORSHIP_AND_APPROVAL。** 本记录配合唯一[课程矩阵](../docs/course_sprint/requirements_matrix.md)，不新增另一套实验门槛，不自行批准合并或最终发布。

## 实际文件与内容

- 团队正式中文PPTX：12页，含目录、数据/标签/用户划分、SDMix、团队A/B、作者参考、正式G3九方法+RF、消融、混淆/错误、配对诊断、一次有界补充、资源和局限；没有备用页。三个定量图是可编辑原生图表并嵌入工作簿，数据表与流程文字可编辑。
- PowerPoint实际只读打开成功并导出12页PDF，原PPTX SHA不变。工具导出与PowerPoint绘制的字体/图表细节有正常差异，代表性原生图页8/10/11已在PowerPoint PDF中检查。
- 负责人完整基础报告：6214中文字，实际Word只读分页10页，含全项目、个人技术分析、主表、补充表、混淆和效率图、引用。DOCX与Word PDF均存在。正文和贡献必须由本人独立修改/确认，不能将AI基础稿当本人已独立成文。
- A/C为两份不同独立提纲与证据索引，完整正文未代写。逐页讲稿预算540秒，问答12题供4–6分钟选择，三人讲解分工明确；真人排练NOT_RUN。
- 共享表/图覆盖主结果、每类、用户、域方向、预测分布、置信区间、资源与三种子波动；原始G3、作者参考、新探索估计量分开。完整清单及SHA见submission_manifest.md与submission_files.sha256。

## 视觉与文件检查

演示文稿使用Codex打包Artifact Tool 2.8.194与Node24、Microsoft YaHei、1280×720。打包最终校验结果为12页、3原生图、嵌入工作簿、0布局问题/0警告、319处文本字体策略通过；12张工具渲染逐页检查，无截断/重叠。制作过程修正了原生表格策略漏声明、Excel字面值精度和字体字段问题，未修改实验数值。展示工作簿仅舍入到0.0001百分点，源JSON/CSV保留精度。

报告使用打包Python3.12/python-docx、A4宋体正文/微软雅黑标题。首选render_docx因本机未打包LibreOffice且无soffice.exe而失败，记录后使用原生Word16.0只读导出。最终报告10页全部检查；引用修订后重渲染，前9页图像SHA与已检查版本完全一致，末页再次检查。标题边框与换行已修复，无缺字或跨页断表。PDF由打包Poppler逐页转图，实际渲染证据保存在本机.tools/course_sprint。完整公开QA摘要见artifacts/course_sprint/delivery_qa.json。

文档元数据只含团队角色或导出工具，无姓名学号、私人邮箱。原始数据、权重、第三方PDF、教师内部原文不提交。PPTX/DOCX/PDF的SHA在提交前及Git blob中复核，避免CRLF问题；原运行JSON字节与公开LF字节指纹分开。

## 科学核验与未完成事项

固定24训练/2smoke完整保存，稳健双向收益FAILED。原G3正式成绩、PR8全部负结果、UCI最高1.71pp与G3反向4.08pp波动、V2/V3漂移、官方NPY UNKNOWN、GPU NOT_RUN都保留。1635旧指纹通过；无USC/HHAR访问，无额外模型搜索。审查流程工具来源Scientific Agent Skills已在负责人报告软件来源引用，不能当性能支持文献。

自动化回归与代码指纹的最终输出见artifacts/course_sprint/verification.txt和evidence.sha256；云端检查以[PR #10](https://github.com/DakerDack/sdmix-domain-generalization-course/pull/10)最新提交为准。普通CI仅静态/合成/已存证据检查，不训练或重新读取目标。没有把旧head的CI称作最新head结果。

负责人最终放行前必须完成：三人各自完整独立报告及贡献确认；身份/学号私下补齐；核对教师原始最新通知、指定模板和截止日期；三人实际排练与口头分工；负责人审核最终版本和正式提交。PR8/PR10均保持Draft/Open/Unmerged，不自动创建完成标签。以上不属于Codex可代签事项。
