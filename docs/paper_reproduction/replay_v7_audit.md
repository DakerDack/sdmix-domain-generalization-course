# Replay V7 · DSADS 复现差距与作者资料请求

## 结论

以[论文表 6](https://arxiv.org/pdf/2206.06629#page=13)为参照，[V6 A 的历史重建](replay_v6_results.md)准确率 21.33%，距 38.32% 低 16.99 pp。这里只引用历史汇总。V7 既未重测 A，也未使用该轨结果选干预。B 是跨受试者、相对时段与位置的开发验证，指标不能用于重算论文差距。四类证据分开保存。

|线路|可复核内容|尚不可作出的判断|
|---|---|---|
|公开实现|[项目页](https://microsoft.github.io/robustlearn/sdmix/)给出 DSADS 四个跨人命令。[当前公开树](../../artifacts/replay_v7/sources.json)内 sdmix 的 16 个 Python 文件，Git blob 与 [a9a986f 快照](../../artifacts/replay_v7/author.json)逐个相同。CPU 移植另有 [V5 指纹](../../artifacts/replay_v5/freeze.json)|没有官方跨位置入口，不能声称复现同一实验|
|公式一致性|[V4](radius_v4_results.md)独立检查式 5b 全类均距|不能把这次修正计入作者代码原版|
|预处理重建|[V6 A](replay_v6_audit.md) 采用 125 点窗、62 点步长、同人同步记录、四源一留出|不可逆推出原数组或位置编号，不能作为防泄漏成绩|
|严格开发|V5、V6 B、V7 同一分组，只在源位置 1、2、3 操作，原段不重叠|封存域无新分数。开发集已反复用于诊断，不是新盲测|

## 逐项追查

下表页码对应论文 65:6–13，代码路径相对 [sdmix](https://github.com/microsoft/robustlearn/tree/e8318b68e04590bff7ffdc2ca230abfdb8555d71/sdmix)。优先级按消除歧义的价值排序，不能把缺失项直接归为成绩差的原因。

|优先核查项|论文和官方代码|实测差异及影响|
|---|---|---|
|1. 数组和标识|§5.1–5.2 表 1–3。datautil/actdata/util.py:19 直接加载 x 与 y，后三列语义为活动、人、位置。cross_people.py:27 按位置值排序并水平拼接，未校验各位置同步键|两条 Azure 链接在 2026-12-23 UTC 再次返回 409，存储账户禁止公开访问。GitHub 公开树未截断，未见对应数组与跨位置加载器，Releases 返回空列表。作者数组形状、行序、单位、重力处理、标准化和编号仍 UNKNOWN。只使用公开请求，无权限绕行|
|2. 域编号和通道|表 2、3 定义 5 域、每窗 9×1×125。datautil/getdataloader.py:8 只注册 cross_people，network/act_network.py:5 默认 45 通道|本地 0–4 为躯干、右臂、左臂、右腿、左腿，按 [UCI](https://archive.ics.uci.edu/dataset/256/daily+and+sports+activities) 文件顺序，九轴为加速度、角速度、磁场各 XYZ。作者位置号与轴顺序未确认。单纯重排五个已报告方向不会改变等权均值|
|3. 窗和行序|第 10 页 50% 重叠，第 12 页窗长 125。表 2 每域 114 万是 8×19×60×125 个帧的量级。datautil/util.py 的 split_trian_val_test 对每域重置 NumPy 种子，按行号洗牌|同仓 [DDLearn](https://github.com/microsoft/robustlearn/blob/e8318b68e04590bff7ffdc2ca230abfdb8555d71/ddlearn/data_preprocess/deal_dsads.py) 重新核对 SHA 与 [V6](../../artifacts/replay_v6/inputs.json) 一致。它按活动、人、s01–60 顺序拼接，活动和人由目录枚举，输出 45 通道 NPZ。它支持步长 62 这种可能性，不能证明 SDMix 使用同样的生成流程|
|4. 划分与选点|第 11 页按源验证选点，源 80/20。train.py:40 起按最小域定步数，严格大于才更新最佳值，同时遍历目标|A 跨位置移植只在锁定后计分。V7 沿用 B 训练人 1–3 段 1–30、选点人 4 段 31–40、源验证人 5–6 段 41–50。官方跨位置的实际索引和加载 RNG 未知|
|5. 超参数|第 12 页给 α ∈ {0.1,0.2,0.5,1,10}、top ∈ {1,2,5}、γ ∈ {10,100,10000,100000}，三次试验、每域 32、150 轮、Adam 0.01、衰减 0.0005|utils/util.py、alg/opt.py 提供默认 α=0.2、top=1、γ=10000、avg、L2、Adam β=(0.5,0.9)。本地固定为这一组。没有把公开四个跨人组合移作五个跨位置最优参数，也未重做搜索|
|6. 半径、混合和梯度|式 5a/b、7–12，alg/util.py:get_class_r、alg/algs/SDMix.py:update、loss/margin_loss.py:LargeMarginLoss|avg 是 64 条批内同类均距再取最大，分母梯度停止，距离双侧截断。额外 256 维瓶颈含归一化，前向未调用其 ReLU。1e−6 下限是本项目保护。CE 替换独立列为消融|

### 仅索引的敏感性验证

[计算脚本](../../scripts/indices_replay_v7.py) 不读取任何传感器数据。每人每类 7500 帧，只保留完整窗。对 152 条序列按人、类别、起点排序，以种子 0 对单位置做行级 80/20。最后一列只交换人和活动两层循环，保持二者内部升序、行号随机种子和样本数不变，统计原验证中被调到训练的记录。此为反事实计算。

|步长|每条窗数|每位置窗数|末尾丢帧|源验证窗|与训练共享帧的窗|完全覆盖的窗|换序移出验证|
|---|---:|---:|---:|---:|---:|---:|---:|
|62|119|18088|59|3618|3610|2256|2872|
|62.5，逐起点向下取整|119|18088|0|3618|3472|2256|2872|
|63|118|17936|4|3588|3442|0|2839|
|125|60|9120|0|1824|0|0|372|

[结果与行号指纹](../../artifacts/replay_v7/indices.json)显示前两种方案连验证行号 SHA256 都相同，原始采样区间却不同。步长 62 只交换循环顺序后，3618 个验证窗仅 746 个相同。因此必须取得原始记录到数组行的映射，单独提供形状、随机种子或行号指纹无法完成核验。没有给这些差异虚构性能贡献。

## 可发送草稿 · 未发送

**Subject — Reproduction details for SDMix DSADS cross-position, Table 6**

Dear SDMix authors,

We are reproducing Table 6 of your 2022 IMWUT paper for a university project. The two DSADS Azure URLs in the public README currently return HTTP 409. The public examples cover cross-person training. Could you help us verify the cross-position protocol?

1. Could you provide authorized links or SHA256, byte size, shape, dtype and axis order for the exact dsads_x.npy and dsads_y.npy files, plus the raw archive version and hash? Are these the same arrays as for cross-person training?
2. Could you share the preprocessing script and commit, sensor IDs 0–4 mapped to body sites, channel order and signs, units, gravity/filtering and any scaling or normalization, including the records used to estimate it?
3. How were the 60 files per subject and activity joined? What were the exact window starts, hop rounding, padding, label base, per-site and per-class counts, and row ordering? A row-to-subject/activity/site/file/start-frame manifest would be especially helpful.
4. Could you provide the five source train/validation and test index manifests or deterministic split code with all seeds, synchronization and overlap rules? We only need structural indices, without test predictions or personal identifiers.
5. Which cross-position loader, model commit, per-fold hyperparameters, radius computation, loss clipping, zero-radius rule, optimizer schedule, trial seeds, checkpoint cadence and validation criterion produced Table 6? Did avg use the whole-class mean or the maximum of within-batch means?

If redistribution is restricted, checksums and scripts alone would help. Thank you for your time.

Best regards,

[Name and institution to be confirmed]
