# 课程07提交材料清单

**材料制作完成，三人独立报告与负责人最终提交验收尚未完成。** 角色身份按用户要求暂占位。详见[g4_audit.md](g4_audit.md)。

团队PPTX12页/对应PDF12页；负责人基础报告约6200中文字、DOCX与Word PDF10页；A/C仅独立提纲；逐页稿9分钟，问答4–6分钟。

完整机器清单：[submission_files.sha256](submission_files.sha256)。以下文件均实际存在；哈希对应当前字节，编辑后须重新导出、视觉核验和更新清单。

|文件|字节|SHA256|
|---|---:|---|
|[defense_qa.md](defense_qa.md)|3391|2360b46069f8a9d8de1218672d42df505f0c87d51e1e1b2802439e645a2bec97|
|[deliverables/SDMix团队正式汇报.pdf](deliverables/SDMix团队正式汇报.pdf)|325723|5f67e293807434933aa7e3f8632df43cd29ecd9518d2d2a20681b0932ef8b157|
|[deliverables/SDMix团队正式汇报.pptx](deliverables/SDMix团队正式汇报.pptx)|78805|cdd43af2165ec08afa2c971f753b5d31dd11f5d72d5c1d12e655e9510bc612e0|
|[deliverables/负责人个人报告初稿.docx](deliverables/负责人个人报告初稿.docx)|240505|7862d86d251201f53c3defbd6a1a35acd2ce2a8ccad865ca3f57968ebdde99f3|
|[deliverables/负责人个人报告审阅版.pdf](deliverables/负责人个人报告审阅版.pdf)|645980|f5865dafb732944613dbc0f782be89accb5db4463ce362dbd881941ec920aef4|
|[g4_audit.md](g4_audit.md)|4024|8dcd075fbec83328d87f87fbeabcbaadc5628221341a44f1d7d90b663d1f7ff5|
|[README.md](README.md)|257|7a52c5b83d442426ddb8449493db883f8a2840ff1fd9b8c3fbc6c92318eaa179|
|[shared/exploratory_main.csv](shared/exploratory_main.csv)|213|ac3a5059ad9b88c25312fc45f09633a465082f5d575a60c602cf9e5b7ff5a656|
|[shared/fig5_target_confusion_matrices.png](shared/fig5_target_confusion_matrices.png)|139011|87f583cd74f148f1accf39f5e61fbd4d9c8db13937ff0eb12e5edab6180b65c6|
|[shared/fig9_resource_target_pareto.png](shared/fig9_resource_target_pareto.png)|70672|58b50b91914621b98e596aba83a1e2712938a23120285f6727f41d7627649d4e|
|[shared/figure_sources.json](shared/figure_sources.json)|769|c427c6deccf6ca49213fadad64aac132a32dc8f415902f4a584af91a562344d4|
|[shared/g3_comparisons.csv](shared/g3_comparisons.csv)|1329|0f8744213a70b77997fcc5237171c7495c6aa75b311e369ba7417fb2ecb2c222|
|[shared/g3_main.csv](shared/g3_main.csv)|2083|3709dafd18c5e795247eeb57e9e86ef0fded5dd4e702d79e44bcbae83caedcc7|
|[shared/g3_per_class.csv](shared/g3_per_class.csv)|9647|a77285724127dfd0e098e5fbba40f4a94078c27f7de14831109ee5123d8a010b|
|[shared/g3_predictions.csv](shared/g3_predictions.csv)|5013|31fba71fe465629795a1f833d8d2726a96a8735a447ba8fc58102145e28dbe15|
|[shared/g3_resources.csv](shared/g3_resources.csv)|1841|65cf3f96262eb60b070f4eeabea47297af451a8155dea95c1e7b04e89ed6e5e1|
|[shared/g3_subjects.csv](shared/g3_subjects.csv)|19203|f6a255c010d980dd3764e23446d209f565d17a89308d9391c2707d6d81a8b249|
|[shared/independent_writing_A.md](shared/independent_writing_A.md)|3220|a564bc7baebb178b5dcb17540d60d982f00c302bb0f6261773f410f087d1edb1|
|[shared/independent_writing_C.md](shared/independent_writing_C.md)|3267|7217e6d92b061cabe52ec4fc025c9703537173c8b637657f93058a5b8f953318|
|[shared/leader_report.md](shared/leader_report.md)|22910|66b8ec929d3aa42c72af3a27a9c6e3b381fa867b1181cddb4976d3f9a0c1c323|
|[shared/material_build.json](shared/material_build.json)|1286|81fcb51a1daca864824a0ddbc0c4fd1f57a015a66a4c7e7154f2d7b0fecfbec3|
|[shared/presentation_data.json](shared/presentation_data.json)|391870|70f3022146886386b181606be4ae54e335f7a1f5f9d40aae025275c97073ff69|
|[shared/README.md](shared/README.md)|3489|702e24cd2a97c3f1532fc5f7151e4808cfeaaaa33d89b4b729b9506ccac8e966|
|[team_speaker_script.md](team_speaker_script.md)|5554|554ce9e6f683314244e41f344b54da6c2a166c1cd7172877b3844d054c2f250e|

## 复现与版本

研究分支research/course-sprint，[PR10](https://github.com/DakerDack/sdmix-domain-generalization-course/pull/10)，执行总线Issue9。预注册8e870e0，真实训练c215a8a；最终归档提交在PR最新head中核对，不以文档SHA循环引用自身。
只读重算：`python -m src.course_sprint.audit`、`python -m src.course_sprint.summarize`。材料生成入口：`python -m src.course_sprint.materials`、打包Node运行`src/course_sprint/presentation.mjs`。不为材料更新重新运行任何目标评测。

## 提交前由本人完成

- [ ] 三人完整个人报告各自独立成稿并确认贡献，不能复制负责人全文换名。
- [ ] 私下填写身份信息；核对教师原始最新通知、模板和截止。
- [ ] 实际9分钟排练及4–6分钟问答演练，确认三人都有口头部分。
- [ ] 负责人审核科学边界、最新CI和文件哈希，决定正式提交。
- [ ] 如需并入main，另行审核；本轮PR8/PR10均未合并，USC继续封存。
