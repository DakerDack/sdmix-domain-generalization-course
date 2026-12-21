# 复现增量与交接

## 结论

训练版本 13cc4b059247d2793ec9097496b1869068438f4e，事前审计 2a608e2。每次100次参数更新，CPU 2线程，非作者完整训练。新数据、重建版本和旧证据互不覆盖。SHAR、DSADS、PAMAP2 和跨位置共17个任务，8法136格，另有语义单项。未运行的80格为 USC 跨人36、四库32、其余三库 GILE 12。表4全库汇总行未运行。不可据此宣布整篇复现。

|论文项目|SDMix 论文准确率|同更新预算短程|差值 pp|
|---|---:|---:|---:|
|SHAR 跨人|62.03|31.43|−30.60|
|DSADS 跨人|91.47|64.34|−27.13|
|PAMAP2 跨人|81.50|66.87|−14.63|
|DSADS 跨位置|38.32|11.52|−26.80|

DSADS 更接近作者命令的历史重建为85.38%，差−6.09pp。作者 NPY 无法公开获取，原始环境、调参、分组和窗法差异未完全消除。[逐格对照](comparison.csv)的 before 列保留旧记录，v1 列指新预算。组0 [图5a及图6重算](figure5a_6.csv) 只覆盖原记录中三法。按原文索引，普通混合8→9三次均为0，SDMix 1→6每次60/120。图6c/7的[近似投影](../../artifacts/paper_v1/embeddings.svg)来自短程组0和组3的种子7，每幅独立 t-SNE，未据此选型。图1–3示意没有原参数，图4结构已对照。图5b和8d/e因USC未跑。图8其他面板、图9及图10参看 [全量结果](results.csv)，scan 的默认点取 person 同组 SDMix，图10横轴以每人每类段数列出。图读数只有近似意义。

|模式|次数|累计单次用时 s|
|---|---:|---:|
|position|135|423.32|
|person|108|321.24|
|shar|108|232.43|
|pam|108|377.59|
|iid|36|117.18|
|scan|51|198.96|
|extension|30|54.97|

计时从每次 fit 入口到测试结束，含验证和保存，不含初次准备数据。进程并行，累计值不等于墙钟。完整逐步检查点记录、每类召回、参数量与混淆在 artifacts/paper_v1 各模式 JSON；数组按 jobs(mode) 零起序号对应本地 .tools/final9/模式_full/序号.pt。SHA 逐一验证，重新加载全部576个文件检查有限性，用 sklearn 重算各矩阵。smoke.json 含短跑与四条失败末行。工程失败含最初 SHAR 超时、GILE master 404 后改用 main、上游 HEAD 的 raw README 返回404、系统 torch DLL 初始化失败及 [两类输入错误](smoke.md)。论文审计使用固定快照。没有从访问失败推断数据不存在。

## P1

[门槛](gate.csv) 按最强参照比较，0到4分别为躯干、右臂、左臂、右腿、左腿。同步约束宏 F1 增量 +4.58/+2.03/−1.26/−3.62/−4.25pp，右臂过门槛但最低召回仅0.42%。其余四处最低召回为零，整体失败。运动和位置覆盖的既有诊断见 [八人外折](../course_sprint/position_resolution.md)。同步方法需要同一原段，不具备跨库同步键，旧双向成绩见 [科学审计](../course_sprint/final_scientific_audit.md)。不追调，不建议消耗 USC。

## 操作

先在新的工作目录核验 SHA256SUMS.txt。Python 3.13，按 configs/models/requirements-b.txt 安装，CPU torch 2.8.0 可从官方 CPU 索引安装。旧阶段复现各看 docs/handoff_A.md、handoff_B.md、handoff_C.md，README 的 G2 描述是历史状态。只核验归档无需下载数据。

```
python scripts/validate_scaffold.py
python -m unittest discover -s tests/course_sprint -p test_paper_v1.py -v
```

若需重建训练，先建立 .tools/final9，并在干净副本执行。按[方案](design.md)取得 SHAR 放在 .tools/final9/shar.zip。按 UCI 231 官方归档解开内层，Protocol 放到 data/raw/pamap2/extracted/PAMAP2_Dataset/Protocol。按 UCI 256 下载并展开嵌套原段。以下命令生成微软快照及重建数组，需网络，已有快照先核对 snapshot.json。将生成的 .tools/recovery/dsads/dsads 下两文件复制到 .tools/course_sprint/dsads。无 Git 的交付副本须先恢复到 VERSION.txt 所列提交或使用源码副本自行建本地 Git 记录并注明新 SHA，不得伪造旧提交。

```
python -m src.performance_recovery.author_data
python -m src.paper_v1 position --smoke
python -m src.paper_v1 position
python -m src.paper_v1 person
python -m src.paper_v1 shar
python -m src.paper_v1 pam
python -m src.paper_v1 iid
python -m src.paper_v1 scan
python -m src.paper_v1 extension
python scripts/close_paper.py
python scripts/paper_embeddings.py
```

先备份旧证据，汇总命令写入当前副本。在另一副本中可用 pypdf、pdfplumber 对固定 references/sdmix.pdf 运行 python scripts/index_paper.py。执行 python -m src.course_sprint.audit 会重写历史科学核验摘要，只可在独立副本运行。教师原始资料、个人材料、原始数据、第三方快照、本地权重与 Git 凭据均不打包。正式 G3 仅读归档，不执行新目标测试。
