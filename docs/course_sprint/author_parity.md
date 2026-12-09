# B0 作者复现准确性对照

本轮定点检查完成；结论为**代码机制核验PASS、官方原NPY预处理PARITY_UNKNOWN**，不宣称严格复现论文表值。证据：[source_audit.json](../../artifacts/course_sprint/source_audit.json)。官方固定源码a9a986f的19个文件SHA重新通过；未重跑旧36次作者矩阵。

| 项目 | 官方cross_people | 本项目作者线与本次核验 | 结论 |
|---|---|---|---|
|输入|NPY X及三列activity/person/position标签；ActList拼五位置|原始UCI ZIP SHA f42ad774…；9120段重建X[45600,9,125]，y[45600,3]；两NPY完整SHA与此前run48026207971一致|重建可重复；不是官方NPY对比|
|类与通道|19类，5位置×9轴→[45,1,125]|同布局；固定p1/a01/s01、p4/a09/s31、p8/a19/s60原45列与重建完全相等|定点排列/值核验PASS|
|分组|[0,1]/[2,3]/[4,5]/[6,7]四组，逐组留出目标|四组×ERM/Mixup/SDMix×3种子=36次已有运行|与课程三轴双库主线分开|
|验证|源组内np.seed(args.seed=0)随机80/20段；不是整人源验证|沿用官方；目标整组独立，但源验证可能共享同人同活动相邻5秒段|不能把作者源验证称严格跨人验证|
|训练|150轮、57步/轮、8551步、每源域batch32，四套公开参数|既有完整矩阵一致；仅CPU、workers0及无效transform依赖迁移|原GPU/旧依赖环境未复验|
|模型选择|定期同时打印源/验证/目标，但只按源验证Accuracy选最早最佳|沿用官方；已见公开基准，不是新独立测试|没有把目标最大值选作成绩|
|机制|原生SDMix；large-margin loss|本轮16个固定样本损失及分类器梯度最大差均0|机制定点PASS|
|控制|该子项目原生仅提供SDMix|ERM/Mixup用同网络/源批次补建；BN路径不同|不能把全部差异归因单个loss|
|原NPY|微软公开下载URL|本轮每个URL仅一次探测，均409 PublicAccessNotPermitted|不绕认证，不再寻找；PARITY_UNKNOWN|
|成绩|论文/README表与项目重建协议并列|既有重建SDMix85.38% Accuracy，ERM差+2.259pp；原表不能直接当相同输入的复现误差|原值见results_S1，不替代G3|

代码：src/performance_recovery/author.py、author_data.py、src/data/rebuild_dsads.py；官方说明：[Microsoft SDMix](https://github.com/microsoft/robustlearn/tree/a9a986f1720569015cff7a48d7f59fe22675e142/sdmix)。现行README标题还出现PACS，不能凭此把表格变成课程协议成绩。保留旧全部日志/负结果；B0按Issue9硬停止条件结束，进入B1。
