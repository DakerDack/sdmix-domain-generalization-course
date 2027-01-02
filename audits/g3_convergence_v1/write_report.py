"""Render audit text from extracted source-only statistics; does not run models."""

import csv
import json
import statistics as st
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read(name):
    return list(csv.DictReader((HERE / name).open(encoding='utf-8-sig')))


def write(name, text):
    (HERE / name).write_text(text, encoding='utf-8')


def table(headers, rows):
    return '\n'.join(['|' + '|'.join(headers) + '|', '|' + '|'.join(['---'] * len(headers)) + '|'] +
                     ['|' + '|'.join(map(str, row)) + '|' for row in rows])


rows = read('summary.csv')
methods = read('method_summary.csv')
direction_names = {'uci_har_to_pamap2': 'UCI-HAR → PAMAP2', 'pamap2_to_uci_har': 'PAMAP2 → UCI-HAR'}
method_names = {'erm': 'ERM', 'mixup': 'Mixup', 'semantic_mixup': 'Semantic', 'margin_mixup': 'Margin',
                'sdmix': 'SDMix', 'sdmix_a': 'SDMix-A', 'sdmix_b': 'SDMix-B', 'sdmix_ab': 'SDMix-A+B', 'coral': '源域 CORAL'}
checks = json.loads((HERE / 'evidence_checks.json').read_text(encoding='utf-8'))
before = json.loads((HERE / 'protected_before.json').read_text(encoding='utf-8'))
counts = Counter(r['category'] for r in rows)

lines = ['# G3 双向跨设备实验：20 Epoch 训练收敛性审计', '',
         '**结论：20 Epoch 不能被认定为已充分收敛，但现有证据也不支持“统一加长训练即可解决跨设备低性能”。** '
         '最后六轮呈现改善、退化和明显波动并存。原版 SDMix 在两个方向均缺少三个种子一致持续改善的证据。'
         '如需追加，值得先做有上限的源域训练预算对照；100/150 Epoch 暂无直接证据支撑。', '',
         '本轮只读取已有 JSON、代码、配置与模型指纹；**新增训练 0、模型推理 0、原始传感器文件访问 0**。'
         '未修改 G3、V1–V7、报告、PPT 或提交包。本报告不是正式结果替换，也不是追加训练授权。', '',
         '## 1. 范围与证据完整性', '',
         f'- 审计基准分支 `{before["branch"]}`，HEAD `{before["head"]}`。',
         '- 仅用首轮正式 G3 run `47784913469`。后续复验 run、V1–V7、论文复现及少样本/目标对齐实验不拼入曲线。',
         '- 2 方向 × 9 CNN 方法 × 3 种子（7、17、27）× 20 Epoch：54 次完整运行、1,080 条逐轮记录。',
         '- 训练样本UCI-HAR 7,352、PAMAP2 5,450；源验证分别2,947、1,749窗；batch=128，每轮分别58、43次更新。网络均26,118参数，三种子沿用同一冻结协议。PAMAP2源验证仅2名受试者，不能把波动理解为新用户总体的不确定性已被充分估计。',
         '- 原始来源：[正式证据说明](../../artifacts/results/g3_v1/README.md)、'
         '[源训练记录目录](../../artifacts/results/g3_v1/source)、'
         '[冻结配置](../../configs/experiments/stage_b_final.v2.approved.json)。',
         f'- 已逐项验证历史清单的 {checks["archive_manifest_entries_verified"]} 个文件 SHA256；1,080 个源验证混淆矩阵重算 Accuracy、Macro-F1、Balanced Accuracy 均与日志一致（容差 1e-12）。',
         '- 54 个源训练/验证受试者集合均不相交；54 个最佳轮次由“源验证 Macro-F1 首次最高”重算，与 result.best 完全一致；54 个 checkpoint SHA 和 selected_source_epoch 均与正式评测元数据相同。',
         '- 随机森林也属于正式对照，但不按 Epoch 训练，因此不适用 20/50/100/150 Epoch 收敛诊断。两方向、三种子的既有 RF 记录单列在 [rf_inventory.csv](rf_inventory.csv)，没有人为补造 RF 曲线。', '',
         table(['指标/记录', '可用性', '处理'], [
             ['Training Loss', '1,080/1,080', '逐轮原值；各方法训练目标不同'],
             ['源验证 Macro-F1 / Accuracy / Balanced Accuracy', '1,080/1,080', '原值并从既有混淆矩阵重算'],
             ['Validation Loss', '0/1,080，NOT_LOGGED', 'CSV 留空；缺失说明图；不反推/不新评测'],
             ['逐轮 LR 原始记录', '0/1,080，NOT_LOGGED', '与代码验证的恒定 LR 分列'],
             ['逐轮实际 checkpoint 写入事件', '未单独留存', '仅列严格创新高规则推得的应保存轮次'],
             ['最终选中模型指纹与轮次', '54/54', '源记录与正式评测元数据交叉核对'],
             ['本地规范路径下的 best.pt/history.json/控制台日志', '未找到正式 run 原件', 'result.json 内嵌完整 history 可用；不声称验证了实物权重']]), '',
         '### 历史版本标识的额外限制', '',
         '54 份 result.provenance.commit 均写为 `5b626cb8c539d5771c37b3b45934cc758e7ad1dc`，'
         '归档说明记载 run head `e581eda97bb290f7b8e111dadfd97c1563233645`。前者本地 Git 对象不可解析，'
         '**不推测二者对应关系，不改写历史字段**。不过全部逐文件代码 SHA 与本地内容一致；'
         '文档所列 run head 的训练入口 SHA 也确认为 '
         '`f8cf00dfb85cff11710c114cd6437c5dfecf48cf34c2c759124183bc803c563f`，'
         '与54份运行记录完全一致。因此可以核查训练循环和 LR，但不能声称 Git 元数据已完全对齐。', '',
         '## 2. 指标定义与判读方法', '',
         'Training Loss 为训练循环的 `mean_loss`：每个 batch 的优化目标取算术平均，'
         '并非按样本加权的全训练集评估损失。最后一个小 batch 与完整 batch 权重相同。'
         '源验证每轮在 `model.eval()` 下取硬预测，只保存分类指标及混淆矩阵，未计算验证损失。', '',
         '- ERM：未混合样本的交叉熵。Mixup：随机混合样本、软标签加权交叉熵。Semantic：按每轮源训练特征半径调整权重的交叉熵。',
         '- Margin、SDMix、A/B/AB：作者式截断 large-margin 目标，可能为负；不是交叉熵。半径、随机混合样本及权重会改变目标，因此训练损失下降不自动代表判别能力提升。',
         '- 源域 CORAL：分类交叉熵 + 源用户协方差惩罚，日志另存两项分量，已保留在 metrics.csv。',
         '- 不跨方法比较损失绝对大小，也不将负损失认作异常。各损失子图纵轴独立，源验证全程子图统一0–100%。', '',
         '在读取具体末段数值前，已写入 [plan.json](plan.json) 并保存哈希。'
         '主比较为 Epoch 18–20 平均减 Epoch 15–17 平均；另报告15–20六点OLS斜率、'
         '20−15单点差、末段范围、连续上升步数、最佳轮次及终轮距最佳差。OLS只用于描述趋势，图中不画拟合或平滑曲线。', '',
         table(['类别', '事先固定的筛查规则'], [
             ['A 可能训练不足/仍有改善', '末段两块F1增加≥0.5pp，六点斜率×5≥0.5pp，20>15，5个相邻变化至少3个为正'],
             ['B 基本稳定', '不满足A/C，块差绝对值<0.5pp、斜率×5绝对值<0.5pp，末段范围≤2pp'],
             ['C 可能过拟合', '块均值训练目标下降≥2%（分母取前块均值绝对值），F1块差≤−0.5pp、斜率×5≤−0.5pp，终轮低于历史最佳≥1pp'],
             ['INCONCLUSIVE / I', '其余矛盾或波动情形；不能强行归为“已经稳定”']]), '',
         '**这些是探索性审计阈值，不是统计显著性检验或教师要求。** '
         '方法级仅在≥2/3种子同属A/B/C时标该多数类别，否则标MIXED；始终展示每个种子。'
         'A也可能只是低于历史最佳的局部反弹，不等于20轮限制了最佳选点性能。', '',
         '## 3. 全部方法、方向和种子的结果', '',
         f'54次运行：A={counts["A"]}，B={counts["B"]}，C={counts["C"]}，INCONCLUSIVE={counts["INCONCLUSIVE"]}。'
         '训练目标末段线性斜率为负40/54；按块均值相对下降≥2%为32/54。'
         '因此损失通常仍下降，但源验证并不普遍同步改善。', '']

for direction, title in direction_names.items():
    subset = [r for r in rows if r['direction'] == direction]
    group = [r for r in methods if r['direction'] == direction]
    lines += [f'### {title}', '',
              table(['方法', '7 / 17 / 27 类别', '方法多数', '最佳轮次 7/17/27', '末段F1块差均值±SD (pp)', '末段斜率均值(pp/轮)'],
                    [[method_names[r['method']], ' / '.join(r[k].replace('INCONCLUSIVE', 'I') for k in ['seed7_category', 'seed17_category', 'seed27_category']),
                      r['category_majority'], r['best_epochs'].replace(';', '/'),
                      f'{float(r["late_f1_block_change_mean_pp"]):+.3f} ± {float(r["late_f1_block_change_sd_pp"]):.3f}',
                      f'{float(r["late_f1_slope_mean_pp_per_epoch"]):+.3f}'] for r in group]), '',
              f'最佳轮次≥15：{sum(int(r["best_epoch"]) >= 15 for r in subset)}/27；'
              f'终轮低于各自历史最佳的平均差为 {st.mean(float(r["best_minus_epoch20_f1_pp"]) for r in subset):.3f}pp。', '',
              f'- [训练损失：全20轮](curves/{direction}__training_loss.png) · '
              f'[末六轮放大](curves/{direction}__training_loss__late.png)',
              f'- [源验证 Macro-F1：全20轮](curves/{direction}__validation_macro_f1.png) · '
              f'[末六轮放大](curves/{direction}__validation_macro_f1__late.png)',
              f'- [验证损失缺失说明](curves/{direction}__validation_loss_missing.png)', '']

lines += ['### 原版 SDMix 单独核查', '',
          table(['方向', '种子', '最佳轮次', '15→20 F1 (pp)', '末段块差(pp)', '末段斜率(pp/轮)', '终轮距最佳(pp)', '类别'],
                [[direction_names[r['direction']], r['seed'], r['best_epoch'], f'{100*float(r["epoch15_f1"]):.2f}→{100*float(r["epoch20_f1"]):.2f}',
                  f'{float(r["block18_20_minus15_17_f1_pp"]):+.3f}', f'{float(r["late_f1_slope_pp_per_epoch"]):+.3f}',
                  f'{float(r["best_minus_epoch20_f1_pp"]):.3f}', r['category']] for r in rows if r['method'] == 'sdmix']), '',
          'SDMix 的最佳轮次分别为正向18/12/13、反向12/11/4，**没有一个在第20轮达到全程最高**。'
          '正向终轮平均源验证 F1 为86.74%，选中 checkpoint平均90.77%；反向为73.13%与78.66%。'
          '这不是目标结果，且正式G3使用最佳源验证checkpoint，并非最终第20轮权重。', '',
          '正向SDMix seed17和反向seed27出现末段上升，但仍分别低于自身历史最佳0.939pp、5.510pp；'
          '不能据此称延长训练一定提高最佳验证成绩。正向seed27则符合C类。', '',
          '11个A中只有1个（正向Semantic seed7）在第20轮达到历史最佳，其余10个均为最佳值以下的局部恢复。'
          '正向Semantic的A/A/C、Margin的A/A/I与反向SDMix-B的A/A/I具有2/3多数A，**没有任何方法方向组合达到三种子一致A**。', '',
          '### 阈值敏感性（不改主结论）', '',
          table(['F1趋势阈值', 'A', 'B', 'C', 'I'],
                [[name] + [Counter(r[key] for r in rows)[c] for c in ['A', 'B', 'C', 'INCONCLUSIVE']]
                 for name, key in [('0.25pp', 'category_threshold_0_25pp'), ('0.5pp（主规则）', 'category'), ('1pp', 'category_threshold_1pp')]]), '',
          '只改变两项F1变化阈值，其余门槛保持不变。分类计数会改变，因此不将A/C计数当作精确自然边界；'
          '“改善不一致、尚不能证明统一预算不足”在三种阈值下仍成立。', '',
          '## 4. 学习率与训练选点审计', '',
          table(['设置', '核查结果'], [
              ['优化器', 'Adam；weight_decay=0.0005'],
              ['初始名义学习率', '0.001'], ['衰减方式', '无 scheduler，训练循环内没有修改 param_groups lr'],
              ['衰减节点', '无'], ['第20轮最终名义学习率', '0.001（配置+匹配代码确定，非逐轮实测日志）'],
              ['选点', '源验证Macro-F1严格创新高保存；相等时保留更早轮次'],
              ['模型文件内容', 'model/config/direction/method/seed/best_epoch/normalization；不含optimizer、scheduler或随机数状态']]), '',
          '[名义学习率图](curves/learning_rate_code_verified.png)明确标为代码验证值；'
          'Adam的自适应更新还依赖梯度与动量，不能将固定名义LR解释为固定实际参数步幅。', '',
          '核查入口：[run.py](../../src/training/run.py)第106行建Adam；116–170行逐轮更新、评估和保存；'
          '153–154行history未记录验证损失或LR；162–167行只在源验证创新高时保存best.pt。'
          '[sdmix.py](../../src/algorithms/sdmix.py)与[coral.py](../../src/algorithms/coral.py)定义优化目标。', '',
          '原配置不存在“20轮专属衰减节点”，但仍不应直接把epochs改成50/100/150：'
          '当前持续恒定0.001，后期波动/退化值得单独核查；长程预算与LR策略必须先冻结并分开验证。'
          '仅从best.pt恢复也不能严格续接完整优化轨迹（缺Adam状态和RNG，且可能停在第4/12轮而非第20轮）。', '',
          '## 5. 图与数据说明', '',
          '- curves/共11种图，每种PNG/PDF/SVG各一份：两方向×训练损失/源验证F1×全程/末段=8，验证损失缺失说明2，LR说明1。',
          '- 每个九宫格覆盖九种方法，分别画种子7/17/27、三种子均值和真实min–max范围；星号为源验证首次最高轮次。没有平滑、插值、目标曲线或外推。',
          '- 逐轮均值、样本标准差（ddof=1）、min/max另存curve_statistics.csv；范围不是置信区间，三个种子不是三个独立人群。',
          '- CSV中的F1为0–1原值，名称带_pp的派生字段为百分点；validation_loss和learning_rate_logged空白是缺失，不能当作0。',
          '- 所有source_result_sha256与source_history_pointer可定位回原始JSON；每轮应保存标志是规则推导，非实际写盘事件证据。', '',
          '## 6. 能回答与不能回答的问题', '',
          '能回答：54次训练完整跑到20轮；部分训练目标仍下降；源验证存在不一致的末段改善与退化；'
          '现有正式评测选的是源验证最佳模型，非统一终轮模型；原版SDMix没有一致的终轮上升趋势。', '',
          '不能回答：缺少验证损失，因此不能核查其数值收敛、概率置信度或校准；没有逐轮训练分类指标/梯度/动量，'
          '不能从训练目标单独判断训练集分类是否饱和；没有50–150轮实际日志，不能预测长程收益。'
          '**源域曲线不能证明目标域跨设备成绩随轮数提高。**', '',
          '本轮未引用目标性能决定类别、优先级或训练预算；只读取正式评测JSON中已存在的模型哈希与选点元数据。'
          '源域验证的多次观察也会产生开发偏差，未来若获批，不能无限按同一验证集挑选预算或种子。', '',
          '追加实验建议见 [recommendation.md](recommendation.md)。**当前状态：审计完成，等待用户批准；不启动任何新训练。**', '']
write('audit.md', '\n'.join(lines))

recommendation = '''# 是否值得追加50/100/150 Epoch：建议（未执行）

**建议只考虑一次有上限的50 Epoch源域预算诊断；不建议现在铺开100或150 Epoch。** 当前20轮的充分收敛未被证实，但多数源验证曲线波动或退化，原版SDMix的三个种子未一致持续上升。长程训练有研究价值，却没有依据承诺能恢复跨设备性能。

## 证据与优先级

1. 优先回答原版SDMix与ERM的预算问题，使用相同两方向、相同种子7/17/27、相同G1受试者与预处理。初始建议仅这两种方法，不扩大GN、模型或超参数搜索。
2. 正向Semantic和Margin、反向SDMix-B的2/3种子有末段回升，可列为次级预算诊断，但没有三种子一致证据，多数回升仍低于旧最佳；不建议因此批量补跑所有方法。
3. 不能把I类说成已稳定，也不能把A类说成已证明训练不足。原版SDMix正向有A/C冲突，反向两种子证据不足、一个A；短程反弹不是全程最佳持续提高。

## 学习率必须先冻结，避免混淆预算与调度

当前为恒定0.001，原配置没有任何衰减。下面是可供下一轮审批的**固定候选协议草案**，不是已运行或已获批方案，不是原论文已确认参数：

- 20轮原配置作为历史参照，不重写。全部新运行从相同种子重新初始化，训练满50轮，按源验证Macro-F1首次最高选点；保存每个epoch的独立权重及完整优化器、RNG和日志。
- 预算单因素对照：50轮恒定0.001，且训练数据顺序/混合/RNG与20轮前缀一致；比对前20轮轨迹，若数值或环境不匹配，应同时在新环境重做20轮参考，单独版本化。这一恒定LR组只用于隔离“多训练30轮”的作用，不能直接视作长程推荐配置。
- 调度独立对照：50轮，1–20轮0.001、21–35轮0.0003、36–50轮0.0001，按epoch固定执行，不使用目标指标，不按验证分数临时改节点。与恒定50轮组仅改变学习率计划，避免将调度收益误归因于训练长度。
- 必须先在源域固定该对照与门槛，再运行。0.0003/0.0001及节点只是需审批的保守工程选项，当前审计没有证明其最优。不要把本建议当作参数搜索邀请。

两方法×两方向×三种子×两LR计划共24次50轮运行；当前源数据量下推算共60,600次optimizer更新（UCI每轮58、PAM每轮43，来自源样本量和batch128）。这是计算预算估算，不是实测运行结果。若只先做原版SDMix，12次50轮运行共30,300次更新；这是更小的首批选择。前缀一致性重跑20轮参考会另增加最多12次20轮、12,120次更新。不得直接启动这些任务。

历史54次20轮累计约54,540次更新；若不加区分地将全部54次改为50/100/150轮，完整预算约136,350/272,700/409,050次更新。因此目前没有必要把所有方法一起扩到150轮。不同方法每次更新代价不同，历史CPU秒数不能直接当未来GPU/云端工期。

## 是否继续到100、150轮

|预算|当前建议|进入条件|
|---|---|---|
|50轮|有条件值得；等待批准后仅做有限源域预算对照|先冻结LR、环境、日志、选点、停止条件；不调用目标评测|
|100轮|暂不建议|50轮有跨种子一致的新源验证最佳、末段仍改善，且静态类召回没有恶化；独立申请协议|
|150轮|目前无依据|不能仅因论文某实验或V5采用150轮就套用G3；仅在明确长程证据与新批准下考虑|

若用户希望事先固定更明确的研究门槛，可采用三种子平均源验证最佳F1相对匹配20轮参考增加≥1pp、至少2/3种子改善、源验证静态类召回无>5pp退化。它们是待审批的诊断标准，不是教师要求或统计显著性保证。建议不扩到100/150轮，除非50轮通过该门槛且所有种子41–50轮仍有明确改善；否则终止这条预算试验。

## 必须补齐的记录

- 每轮训练总目标及可分解项；未混合训练集分类指标如需检查，明确设为新诊断。
- 每轮源验证统一未混合交叉熵、Accuracy、Macro-F1、Balanced Accuracy、每类Recall；margin训练目标与验证交叉熵含义不同，分别命名。
- epoch开始/结束名义LR、optimizer/scheduler状态、完整随机数状态、代码/数据/配置SHA、环境与耗时。
- 每epoch权重或可精确续跑checkpoint；源验证最佳选点表。所有失败、负结果和种子保留。

不得依靠目标批次统计、目标标签或已有目标成绩决定预算、LR或选点。已打开的G3目标不再是新盲测；即使未来获批评测，也只能作为单独、事先固定的追踪实验，不替换G3历史正式结果。本轮所有建议均为NOT RUN；报告/PPT/个人包不更新。
'''
write('recommendation.md', recommendation)

rf_rows = []
for direction in direction_names:
    path = ROOT / 'artifacts/baselines/stage_a_rf_v1' / f'{direction}.json'
    source = json.loads(path.read_text(encoding='utf-8'))
    for seed in [7, 17, 27]:
        target = ROOT / 'artifacts/results/g3_v1/targets/rf' / direction / 'random_forest' / f'{seed}.json'
        assert target.is_file()
        rf_rows.append({'direction': direction, 'method': 'random_forest', 'seed': seed,
                        'epoch_audit': 'NOT_APPLICABLE', 'reason': 'Random Forest has no epoch-based neural optimization',
                        'source_record': path.relative_to(ROOT).as_posix(),
                        'formal_record_exists': True, 'formal_record': target.relative_to(ROOT).as_posix(),
                        'source_validation_macro_f1_mean': source['outer']['summary']['macro_f1']['mean']})
with (HERE / 'rf_inventory.csv').open('w', newline='', encoding='utf-8-sig') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rf_rows[0]))
    writer.writeheader()
    writer.writerows(rf_rows)
print('Wrote audit.md, recommendation.md, rf_inventory.csv')
