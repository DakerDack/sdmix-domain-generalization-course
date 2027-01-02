# G3 20 Epoch 收敛性审计

先读 [audit.md](audit.md)，再读 [recommendation.md](recommendation.md)。本目录独立于G3历史、V1–V7与最终报告/PPT；新增训练和推理均为0。等待用户批准后才能开展任何追加训练。

|文件|用途|
|---|---|
|[audit.md](audit.md)|完整结论、两方向九方法三种子分类、局限与证据|
|[recommendation.md](recommendation.md)|50/100/150轮预算和学习率建议，全部NOT RUN|
|[metrics.csv](metrics.csv)|1,080条逐轮原值、缺失标志、来源指针及SHA|
|[summary.csv](summary.csv)|54个CNN运行的最佳轮次、末段趋势及类别|
|[method_summary.csv](method_summary.csv)|18个方向×方法组合的三种子对照；不掩盖种子冲突|
|[curve_statistics.csv](curve_statistics.csv)|每轮三种子均值、样本SD、min/max；不含插值|
|[late_epochs.csv](late_epochs.csv)|metrics中15–20轮的原值子集|
|[checkpoint_inventory.csv](checkpoint_inventory.csv)|54个模型记录的选点/指纹对应关系及本地文件可用性|
|[rf_inventory.csv](rf_inventory.csv)|6组随机森林正式记录，Epoch审计不适用|
|[curves/](curves/)|8个真实曲线九宫格、2张验证损失缺失说明、1张代码验证LR说明，PNG/PDF/SVG各一份|
|[plan.json](plan.json)|看末段数据前固定的判读规则|
|[evidence_checks.json](evidence_checks.json)|历史清单117项SHA与训练证据核验|
|[verification.json](verification.json)|CSV原值比对、派生统计及2,790个既有文件保护检查|
|[execution_notes.md](execution_notes.md)|离线复查命令、环境问题与访问限制|
|[SHA256SUMS.txt](SHA256SUMS.txt)|本轮可交付文件SHA256，不包含自身及临时缓存|

`validation_loss`、`learning_rate_logged`的空白是NOT_LOGGED，不能当作0。`learning_rate_code_verified=0.001`来自哈希匹配的代码及配置；checkpoint_save_expected_from_rule只是规则推导，未冒充实际写盘日志。分类I表示波动/矛盾或证据不足，不等于收敛。查看曲线时注意末六轮子图使用独立放大的纵轴。

原始正式记录完整保留在 [G3归档](../../artifacts/results/g3_v1/README.md)。本轮未重新生成或修改提交报告、PPT和个人压缩包。
