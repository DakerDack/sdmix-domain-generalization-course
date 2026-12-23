# Replay V7 · 复核与数据字典

## 只读核验

从分支根目录执行，使用 Python 3.13.3、PyTorch 2.8.0+cpu、NumPy 2.3.4、scikit-learn 1.7.2 与项目依赖。公开表格的核验不读取传感器文件。保留 Git LF 与 V6 指定的原始字节。

```powershell
python scripts/check_replay_v7.py
python -m unittest discover -s tests/course_sprint -p test_replay_v7.py -v
python scripts/validate_scaffold.py
```

原机器可加 `python scripts/check_replay_v7.py --local`。该命令逐步比对本地轨迹、原训练日志、作者代码文件和 CE 选点文件哈希。原始日志、诊断中间文件与权重只在本地 .tools/replay_v7 保存，另打包 .tools/SDMix_Replay_V7_evidence_local.zip。没有原始数据和历史权重时无法从头回放。

## 原始字段

* fixed.jsonl 每个 job 一行。方法、留出位置、种子依次编码。位置 1、2、3 对应右臂、左臂、右腿。sites 中训练与独立验证按位置分开，只有训练位置出现 train。geometry 的 center_dist 按 19 类严格上三角行优先顺序，variance 为各类到中心平方欧氏距离的均值，mean_radius 是全类均距。类别顺序沿用 [V5](../../scripts/check_replay_v5.py)。实际分批半径见 gradients.jsonl 的 radius，依源位置升序。
* timeline.jsonl 每条记录对应一次原样重演，intervals 中 dead 是刷新时源训练全体在第二层的全零行数。means 按 margin、旁算 CE、每次更新 64 条混合样本中的死亡数、卷积块 1 / 卷积块 2 / 瓶颈 / 分类头梯度范数排列。区间从当前刷新步到下一刷新步之前，尾区间止于 8015。peak_step 为区间内总梯度最大步。文件指纹对应本地同名目录。steps.npy 逐步保存这七列，refresh.jsonl 逐位置逐刷新保存 19 类原值和死亡计数。floor_events.csv 可直接查询每次触底。
* development.json 为复核时生成的源域输入 SHA256。每组依次为 x float32 和 y int64 的小端 C 顺序字节。probe.json 前九项为 BN 错分与下界检查，后九项为后置 GN 去偏移的独立验证。ce_training.jsonl 保存 9 条轨迹及权重 SHA。stdout 沿用 V6 输出骨干名 bn，实际损失由 method=bn_ce 和锁定的 CE 替换脚本确定。ce_scores.jsonl 和 probe.json 的 cm 为真值行、预测列。ce_postcheck.jsonl 用逆序批量 17 复核原批量 64 预测。CE 没有 margin 截断，其中 hypothetical_wrong_clip 仅为把相同判据作用在其输出上的反事实检查。
* pairs.csv 所有成绩以百分数给出。summary.json 的 mean、sd、delta、sd_delta 顺序为 Accuracy、Macro-F1、BA 和按类召回。先对每个种子等权平均三个位置，后取样本标准差。delta 相对同一位置与种子的 BN。基线相对自身的 failed 字段不作候选结论。

## 仅在新副本复跑

保留 [V5](replay_v5_results.md) 与 [V6](replay_v6_results.md) 的冻结文件、源训练数据、27 份 B 轨权重及 CPU 快照。在空白 V7 输出路径运行，已有证据文件使用独占创建。不要清空历史目录。公开链接日后可能变更。下行是依赖顺序，来源检查独立于建模。

```powershell
python -m src.replay_v7
python scripts/trace_replay_v7.py all
python scripts/sources_replay_v7.py
python scripts/indices_replay_v7.py
python scripts/gradient_replay_v7.py
python scripts/controls_replay_v7.py probe
python scripts/check_replay_v7.py --timeline --collect --events --local
python scripts/controls_replay_v7.py fit 5
python scripts/controls_replay_v7.py score
python scripts/postcheck_replay_v7.py
python scripts/check_replay_v7.py --save --sensitivity --hash-inputs --local
```

原运行中时序重演和固定权重诊断在独立进程并行，CE 在所有重演匹配后启动。选点按原配置，源验证只在九次训练全部完成后计分。lock.json 绑定控制脚本、预设与上游指纹。不可将重新运行的时长、联网时间戳等同于原文件字节。
