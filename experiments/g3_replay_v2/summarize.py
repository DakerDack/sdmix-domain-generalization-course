"""Post-freeze analysis of all Replay V2 runs. No data loading or model selection."""

import csv
import hashlib
from collections import Counter
import json
import math
import os
from pathlib import Path
import statistics as st
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_id(job):
    return '__'.join(str(job[k]) for k in ['direction','method','strategy','seed'])


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

NAMES = {'uci_har_to_pamap2': 'UCI-HAR -> PAMAP2', 'pamap2_to_uci_har': 'PAMAP2 -> UCI-HAR'}


def mean(values):
    return st.mean(list(values))


def slope(values):
    mid = (len(values) - 1) / 2
    return sum((i - mid) * value for i, value in enumerate(values)) / sum((i - mid) ** 2 for i in range(len(values)))


def table(headers, rows):
    return '\n'.join(['|' + '|'.join(headers) + '|', '|' + '|'.join(['---'] * len(headers)) + '|'] +
                     ['|' + '|'.join(map(str, row)) + '|' for row in rows])


def summarize():
    assert read(HERE / 'target_evaluation_complete.json')['status'] == 'PASS'
    plan = read(HERE / 'plan.json')
    labels = read(ROOT / 'configs/protocol.v1.json')['labels']
    histories, rows, epoch_rows, targets, confusions, weights = {}, [], [], [], [], []
    for job in plan['jobs']:
        identifier = run_id(job)
        out = HERE / 'runs' / identifier
        history = [json.loads(line) for line in (out / 'history.jsonl').read_text(encoding='utf-8').splitlines()]
        result = read(out / 'result.json')
        histories[identifier] = history
        row = {**job, 'epochs': len(history), 'parameters': result['parameters'], 'training_seconds': result['total_seconds']}
        for h in history:
            e = {k: v for k, v in h.items() if k != 'source_validation'}
            for label in labels:
                e[f'source_recall_{label}'] = h['source_validation']['classes'][label]['recall']
            epoch_rows.append(e)
            weights.append({'run_id': identifier, 'epoch': h['epoch'], 'path': f'checkpoints/{identifier}/epoch_{h["epoch"]:03d}.pt',
                            'file_sha256': h['checkpoint_sha256'], 'model_state_sha256': h['model_state_sha256']})
        for alias, epoch in result['selectors'].items():
            target = read(HERE / 'target_results' / identifier / f'epoch_{epoch:03d}.json')
            m = target['overall']
            selected = history[epoch - 1]
            entry = {**job, 'alias': alias, 'epoch': epoch, 'accuracy': m['accuracy'], 'macro_f1': m['macro_f1'],
                     'balanced_accuracy': m['balanced_accuracy'], 'scope': target['scope']}
            for label in labels:
                entry[f'recall_{label}'] = m['classes'][label]['recall']
            targets.append(entry)
            for i, true in enumerate(labels):
                for j, predicted in enumerate(labels):
                    confusions.append({**job, 'alias': alias, 'epoch': epoch, 'true': true, 'predicted': predicted,
                                       'count': m['confusion'][i][j]})
            if alias.startswith('best_source'):
                budget = int(alias[len('best_source'):])
                row[f'best_epoch_{budget}'] = epoch
                for metric in ['macro_f1', 'accuracy', 'balanced_accuracy']:
                    row[f'source_{metric}_{budget}'] = selected['source_validation'][metric]
                    row[f'target_{metric}_{budget}'] = m[metric]
                row[f'source_ce_{budget}'] = selected['source_validation_ce']
                for label in labels:
                    row[f'source_recall_{label}_{budget}'] = selected['source_validation']['classes'][label]['recall']
                    row[f'target_recall_{label}_{budget}'] = m['classes'][label]['recall']
        tail = [h['source_validation_macro_f1'] for h in history[40:]]
        row['source_f1_sd_epochs41_50'] = st.stdev(tail)
        row['source_f1_range_epochs41_50'] = max(tail) - min(tail)
        row['source_f1_mean_epochs41_50'] = mean(tail)
        row['source_f1_fitted_change_epochs41_50'] = slope(tail) * 9
        row['source_gain50_minus20_pp'] = 100 * (row['source_macro_f1_50'] - row['source_macro_f1_20'])
        row['target_gain50_minus20_pp'] = 100 * (row['target_macro_f1_50'] - row['target_macro_f1_20'])
        historical = read(ROOT / 'artifacts/results/g3_v1/source' / job['direction'] / job['method'] / str(job['seed']) / 'result.json')
        row['historical_G3_best_source_f1'] = historical['best']['metrics']['macro_f1']
        row['historical_G3_best_epoch'] = historical['best']['epoch']
        row['source20_minus_historical_pp'] = 100 * (row['source_macro_f1_20'] - row['historical_G3_best_source_f1'])
        rows.append(row)
    write_csv(HERE / 'metrics.csv', epoch_rows)
    write_csv(HERE / 'summary.csv', rows)
    write_csv(HERE / 'target_metrics.csv', targets)
    write_csv(HERE / 'target_confusions.csv', confusions)
    write_csv(HERE / 'checkpoint_manifest.csv', weights)
    aggregates, pairs, recommendations = [], [], []
    for d in NAMES:
        for m in ['erm', 'sdmix']:
            for strategy in ['constant', 'step25']:
                group = [r for r in rows if (r['direction'], r['method'], r['strategy']) == (d, m, strategy)]
                aggregate = {'direction': d, 'method': m, 'strategy': strategy}
                for budget in [20, 25, 50]:
                    for split in ['source', 'target']:
                        for metric in ['macro_f1', 'accuracy', 'balanced_accuracy']:
                            values = [r[f'{split}_{metric}_{budget}'] for r in group]
                            aggregate[f'{split}_{metric}_{budget}_mean'] = mean(values)
                            aggregate[f'{split}_{metric}_{budget}_sd'] = st.stdev(values)
                for k in ['source_gain50_minus20_pp', 'target_gain50_minus20_pp', 'source_f1_sd_epochs41_50']:
                    aggregate[k + '_mean'] = mean(r[k] for r in group)
                    aggregate[k + '_sd'] = st.stdev(r[k] for r in group)
                aggregates.append(aggregate)
                for r in group:
                    pair = {'comparison': 'budget50_minus20', 'direction': d, 'method': m, 'strategy': strategy, 'seed': r['seed']}
                    for split in ['source', 'target']:
                        for metric in ['macro_f1', 'accuracy', 'balanced_accuracy']:
                            pair[f'{split}_{metric}_delta_pp'] = 100 * (r[f'{split}_{metric}_50'] - r[f'{split}_{metric}_20'])
                    pairs.append(pair)
                source_gain = mean(r['source_macro_f1_50'] - r['source_macro_f1_20'] for r in group)
                n_up = sum(r['source_macro_f1_50'] > r['source_macro_f1_20'] for r in group)
                static_drop = min(mean(r[f'source_recall_{label}_50'] - r[f'source_recall_{label}_20'] for r in group) for label in ['sitting', 'standing', 'lying'])
                ongoing = all(r['source_f1_fitted_change_epochs41_50'] >= .005 for r in group)
                passed = source_gain >= .01 and n_up >= 2 and static_drop >= -.05 and ongoing
                recommendations.append({'direction': d, 'method': m, 'strategy': strategy, 'source_gain_mean_pp': 100 * source_gain,
                                        'seeds_improved': n_up, 'worst_source_static_recall_change_pp': 100 * static_drop,
                                        'all3_seeds_still_improving_last10': ongoing, 'source_only_gate_pass': passed,
                                        'recommendation': 'CONSIDER_100_ONLY_WITH_NEW_APPROVAL' if passed else 'DO_NOT_EXTEND_TO_100_OR_150'})
            for seed in [7, 17, 27]:
                a, b = [next(r for r in rows if (r['direction'], r['method'], r['seed'], r['strategy']) == (d, m, seed, strategy)) for strategy in ['constant', 'step25']]
                pair = {'comparison': 'step25_minus_constant_at50', 'direction': d, 'method': m, 'strategy': 'paired', 'seed': seed}
                for split in ['source', 'target']:
                    for metric in ['macro_f1', 'accuracy', 'balanced_accuracy']:
                        pair[f'{split}_{metric}_delta_pp'] = 100 * (b[f'{split}_{metric}_50'] - a[f'{split}_{metric}_50'])
                pairs.append(pair)
    write_csv(HERE / 'aggregate.csv', aggregates)
    write_csv(HERE / 'paired.csv', pairs)
    write_csv(HERE / 'source_only_recommendation_gate.csv', recommendations)
    return histories, rows, aggregates, pairs, targets, recommendations


def plots(histories, rows, targets):
    os.environ['MPLCONFIGDIR'] = str(HERE / '.mplcache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    folder = HERE / 'curves'; folder.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42})
    colors = {'constant': '#0072B2', 'step25': '#D55E00'}
    def save(fig, name):
        fig.savefig(folder / f'{name}.png', dpi=150, bbox_inches='tight')
        fig.savefig(folder / f'{name}.pdf', bbox_inches='tight')
        plt.close(fig)
    for d in NAMES:
        for method in ['erm', 'sdmix']:
            fig, axs = plt.subplots(3, 4, figsize=(17, 10))
            for ri, (metric, title, factor) in enumerate([('training_loss', 'Training objective', 1),
                                                          ('source_validation_ce', 'Source-validation CE', 1),
                                                          ('source_validation_macro_f1', 'Source-validation Macro-F1 (%)', 100)]):
                for ci, seed in enumerate([7, 17, 27]):
                    ax = axs[ri, ci]
                    for strategy in ['constant', 'step25']:
                        identifier = run_id(dict(direction=d, method=method, strategy=strategy, seed=seed))
                        ax.plot(range(1, 51), [factor * h[metric] for h in histories[identifier]], color=colors[strategy], label=strategy)
                    ax.set_title(f'Seed {seed}'); ax.set_ylabel(title)
                ax = axs[ri, 3]
                for strategy in ['constant', 'step25']:
                    values = [[factor * h[metric] for h in histories[run_id(dict(direction=d, method=method, strategy=strategy, seed=seed))]] for seed in [7, 17, 27]]
                    ax.plot(range(1, 51), [mean(v) for v in zip(*values)], color=colors[strategy], lw=2)
                    ax.fill_between(range(1, 51), [min(v) for v in zip(*values)], [max(v) for v in zip(*values)], color=colors[strategy], alpha=.15)
                ax.set_title('Mean + observed seed min-max')
            for ax in axs.flat:
                for epoch in [20, 25, 50]: ax.axvline(epoch, color='gray', ls='--', lw=.7)
                ax.set_xticks([1, 20, 25, 50]); ax.set_xlim(1, 50); ax.set_xlabel('Epoch'); ax.grid(alpha=.2)
            fig.suptitle(f'{NAMES[d]} | {method.upper()} | All 6 paired runs | Lines at epochs 20 / 25 / 50', fontsize=15)
            fig.legend(handles=[Line2D([0], [0], color=c, label=s) for s, c in colors.items()], loc='lower center', ncol=2)
            fig.tight_layout(rect=(0, .04, 1, .96)); save(fig, f'{d}__{method}__all_curves')
        # Compare both methods, both LR strategies and both matched source-selected budgets.
        fig, axs = plt.subplots(1, 2, figsize=(13, 5))
        combos = [(m, s) for m in ['erm', 'sdmix'] for s in ['constant', 'step25']]
        for ax, split in zip(axs, ['source', 'target']):
            for pos, (method, strategy) in enumerate(combos):
                group = [r for r in rows if (r['direction'], r['method'], r['strategy']) == (d, method, strategy)]
                for offset, budget, color in [(-.16, 20, '#777777'), (.16, 50, colors[strategy])]:
                    values = [100 * r[f'{split}_macro_f1_{budget}'] for r in group]
                    ax.bar(pos + offset, mean(values), .29, color=color, alpha=.8,
                           yerr=st.stdev(values), capsize=4)
                    ax.scatter([pos + offset] * 3, values, s=20, color='black', zorder=3)
            ax.set_xticks(range(4), [m.upper() + '\n' + s for m, s in combos]); ax.set_ylabel('Macro-F1 (%)')
            ax.set_title(split.capitalize() + (' (exploratory)' if split == 'target' else ' validation'))
            ax.grid(axis='y', alpha=.2)
        fig.suptitle(NAMES[d] + ' | Grey = best within20; colored = best within50 | mean +/- sample SD; dots = all3 seeds')
        fig.tight_layout(); save(fig, d + '__budget_method_comparison')
        fig, axs = plt.subplots(4, 3, figsize=(14, 17))
        for ri, (method, strategy) in enumerate(combos):
            for ci, seed in enumerate([7, 17, 27]):
                job = dict(direction=d, method=method, strategy=strategy, seed=seed)
                row = next(r for r in rows if (r['direction'], r['method'], r['strategy'], r['seed']) == (d, method, strategy, seed))
                cm = read(HERE / 'target_results' / run_id(job) / f"epoch_{row['best_epoch_50']:03d}.json")['overall']['confusion']
                matrix = [[v / sum(line) if sum(line) else 0 for v in line] for line in cm]
                ax = axs[ri, ci]; ax.imshow(matrix, vmin=0, vmax=1, cmap='Blues')
                for i in range(6):
                    for j in range(6):
                        ax.text(j, i, str(cm[i][j]), ha='center', va='center', fontsize=8,
                                color='white' if matrix[i][j] > .55 else 'black')
                ax.set_title(f'{method.upper()} {strategy} | seed{seed} | selected epoch{row["best_epoch_50"]}')
                names = ['walk', 'up', 'down', 'sit', 'stand', 'lie']
                ax.set_xticks(range(6), names, rotation=40); ax.set_yticks(range(6), names)
                ax.set_xlabel('Predicted'); ax.set_ylabel('True')
        fig.suptitle(NAMES[d] + ' | Best-source50 target confusion | Color = within-true-class fraction; text = actual counts', fontsize=14)
        fig.tight_layout(rect=(0, 0, 1, .97)); save(fig, d + '__target_confusions_all12')
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    for ax, d in zip(axs, NAMES):
        combos = [(m, s) for m in ['erm', 'sdmix'] for s in ['constant', 'step25']]
        for i, (m, strategy) in enumerate(combos):
            group = [r for r in rows if (r['direction'], r['method'], r['strategy']) == (d, m, strategy)]
            ax.scatter([r['best_epoch_50'] for r in group], [i - .12, i, i + .12], color=colors[strategy], s=55)
            for r, offset in zip(group, [-.12, 0, .12]): ax.text(r['best_epoch_50'] + .4, i + offset, str(r['seed']), fontsize=8)
        ax.set_yticks(range(4), [m.upper() + ' ' + s for m, s in combos]); ax.set_xlim(0, 53)
        for e in [20, 25, 50]: ax.axvline(e, ls='--', color='gray', alpha=.6)
        ax.set_title(NAMES[d]); ax.set_xlabel('Selected best-source epoch (labels = seeds)')
    fig.tight_layout(); save(fig, 'best_epoch_distribution')
    fig, ax = plt.subplots(figsize=(10, 4))
    for strategy in colors:
        values = [h['learning_rate'] for h in histories[run_id(dict(direction=list(NAMES)[0], method='erm', strategy=strategy, seed=7))]]
        ax.step(range(1, 51), values, where='post', label=strategy, color=colors[strategy])
    for epoch in [20, 25, 50]: ax.axvline(epoch, ls='--', color='gray', lw=.8)
    ax.set(xlabel='Epoch', ylabel='Actual nominal LR used', xticks=[1, 20, 25, 50])
    ax.annotate('Epoch26: 0.0001',xy=(26,.0001),xytext=(31,.00043),arrowprops={'arrowstyle':'->','color':'gray'})
    ax.legend(); ax.grid(alpha=.2)
    fig.tight_layout(); save(fig, 'learning_rate_actual')


def reports(rows, aggregates, pairs, recommendations):
    labels = read(ROOT / 'configs/protocol.v1.json')['labels']
    frozen = read(HERE / 'evaluation_freeze.json')
    done = read(HERE / 'target_evaluation_complete.json')
    lines = ['# G3 Replay V2：50 Epoch有限预算对照结果', '',
             '**24/24次训练均从头初始化并跑满50轮；未缩减预算、未提前停止。** '
             '本轮只比较ERM和原版SDMix、两个方向、7/17/27三个种子、恒定LR与第26轮降至0.0001。'
             '不替换G3正式结果；目标评测属于已观察目标上的探索性追踪，不能称独立盲测。', '',
             f'- 事前方案：[plan.json](plan.json)，SHA256 `{sha(HERE / "plan.json")}`。',
             f'- 训练完成后冻结：[evaluation_freeze.json](evaluation_freeze.json)，SHA256 `{sha(HERE / "evaluation_freeze.json")}`。',
             f'- 共1,200条逐轮指标、1,200份独立epoch checkpoint、144个事前指定选点别名；最终统一评测{done["unique_model_epoch_evaluations"]}个去重的run/epoch，不按目标结果选择任何模型。',
             '- 全部原始代码/数据协议保持不变；训练数据来自方向专属源缓存，目标输入在全24项完成并冻结后才导出。',
             '- 源数据压缩包SHA、实际使用的解压文件ZIP CRC/SHA、源训练/验证人群、归一化与旧G3记录全部核对；模型26,118参数，CPU每worker2线程。',
             '- 首项单路完整50轮并验证全部权重后，调度最多2路，并根据可用内存限制第二路启动。', '',
             '## 主要结果：同轨迹前20轮最佳与前50轮最佳', '',
             '所有表格均为三种子均值±样本标准差，单位为%。20轮参照来自本轮前20轮源验证最佳；'
             '并非历史Linux运行或终轮20权重。两种LR在前25轮模型张量逐epoch完全相同，确认配对。'
             'best50可选择更多checkpoint，因此源验证最大值非下降有选择机会因素，不是独立泛化保证。', '',
             table(['方向', '方法', 'LR', '源F1 20→50', '目标F1 20→50', '目标配对变化pp'],
                   [[NAMES[a['direction']], a['method'].upper(), a['strategy'],
                     f"{100*a['source_macro_f1_20_mean']:.2f}±{100*a['source_macro_f1_20_sd']:.2f} → {100*a['source_macro_f1_50_mean']:.2f}±{100*a['source_macro_f1_50_sd']:.2f}",
                     f"{100*a['target_macro_f1_20_mean']:.2f}±{100*a['target_macro_f1_20_sd']:.2f} → {100*a['target_macro_f1_50_mean']:.2f}±{100*a['target_macro_f1_50_sd']:.2f}",
                     f"{a['target_gain50_minus20_pp_mean']:+.2f}±{a['target_gain50_minus20_pp_sd']:.2f}"] for a in aggregates]), '',
             '## 全部种子与最佳轮次', '',
             table(['方向', '方法', 'LR', '种子', '最佳轮次20/25/50', '源F1增量pp', '目标F1增量pp', '末10轮源F1 SD(pp)'],
                   [[NAMES[r['direction']], r['method'], r['strategy'], r['seed'],
                     f"{r['best_epoch_20']}/{r['best_epoch_25']}/{r['best_epoch_50']}",
                     f"{r['source_gain50_minus20_pp']:+.3f}", f"{r['target_gain50_minus20_pp']:+.3f}",
                     f"{100*r['source_f1_sd_epochs41_50']:.3f}"] for r in rows]), '',
             '## 学习率衰减的配对影响', '']
    lr_rows = []
    for d in NAMES:
        for method in ['erm', 'sdmix']:
            p = [x for x in pairs if x['comparison'] == 'step25_minus_constant_at50' and x['direction'] == d and x['method'] == method]
            source_delta = [x['source_macro_f1_delta_pp'] for x in p]; target_delta = [x['target_macro_f1_delta_pp'] for x in p]
            stable = {strategy: mean(100*r['source_f1_sd_epochs41_50'] for r in rows if (r['direction'], r['method'], r['strategy']) == (d, method, strategy)) for strategy in ['constant', 'step25']}
            lr_rows.append([NAMES[d], method.upper(), f'{mean(source_delta):+.3f}±{st.stdev(source_delta):.3f}',
                            f'{mean(target_delta):+.3f}±{st.stdev(target_delta):.3f}',
                            f"{stable['constant']:.3f}→{stable['step25']:.3f}",
                            '/'.join(f'{v:+.2f}' for v in target_delta)])
    lines += [table(['方向', '方法', '源F1 Step−Const(pp)', '目标F1 Step−Const(pp)', '末10轮源F1 SD Const→Step(pp)', '目标三种子变化pp'], lr_rows), '',
              '末10轮SD衡量同一个种子的epoch波动；主表三种子SD衡量种子间波动，二者不能混用。'
              'paired.csv保留Accuracy/Macro-F1/Balanced Accuracy逐种子变化，aggregate.csv含所有均值与SD。', '',
              '### 验证交叉熵是否收敛', '',
              '下表为逐轮源验证CE的区间均值，再对三个种子等权平均；不参与任何选点。'
              '两个方法训练目标不同，不能拿训练loss绝对数值跨方法排名。SDMix的训练margin目标下降时，'
              '验证CE仍可能上升，说明F1局部提高不等于概率损失/置信度已经改善。', '',
              table(['方向','方法','LR','源验证CE 15–20轮→41–50轮'],
                    [[NAMES[d],m,strategy,
                      '{:.4f}→{:.4f}'.format(
                          mean(mean(h['source_validation_ce'] for h in [json.loads(line) for line in (HERE/'runs'/run_id(dict(direction=d,method=m,strategy=strategy,seed=seed))/'history.jsonl').read_text(encoding='utf-8').splitlines()][14:20]) for seed in [7,17,27]),
                          mean(mean(h['source_validation_ce'] for h in [json.loads(line) for line in (HERE/'runs'/run_id(dict(direction=d,method=m,strategy=strategy,seed=seed))/'history.jsonl').read_text(encoding='utf-8').splitlines()][40:50]) for seed in [7,17,27]))]
                     for d in NAMES for m in ['erm','sdmix'] for strategy in ['constant','step25']]), '',
              '## 50轮预算选中模型的完整目标指标', '',
              table(['方向','方法','LR','Accuracy %','Macro-F1 %','Balanced Accuracy %'],
                    [[NAMES[a['direction']],a['method'],a['strategy']] +
                     [f"{100*a['target_'+metric+'_50_mean']:.2f}±{100*a['target_'+metric+'_50_sd']:.2f}"
                      for metric in ['accuracy','macro_f1','balanced_accuracy']] for a in aggregates]), '',
              '## 对训练预算的敏感性：ERM与SDMix', '',
              table(['方向', 'LR', 'ERM源F1预算收益pp', 'SDMix源F1预算收益pp', 'ERM目标F1预算变化pp', 'SDMix目标F1预算变化pp'],
                    [[NAMES[d], strategy] + [f"{next(a for a in aggregates if (a['direction'],a['method'],a['strategy'])==(d,m,strategy))[field]:+.3f}"
                                             for field in ['source_gain50_minus20_pp_mean','target_gain50_minus20_pp_mean'] for m in ['erm','sdmix']]
                     for d in NAMES for strategy in ['constant','step25']]), '',
              f"24组配对中，源验证最佳值提高{sum(r['source_gain50_minus20_pp']>1e-10 for r in rows)}组，"
              f"其中目标F1提高{sum(r['source_gain50_minus20_pp']>1e-10 and r['target_gain50_minus20_pp']>1e-10 for r in rows)}组、"
              f"降低{sum(r['source_gain50_minus20_pp']>1e-10 and r['target_gain50_minus20_pp'] < -1e-10 for r in rows)}组。"
              '这是固定配对结果的描述，不是24个独立人群或因果效应估计；两LR方案共享前25轮参照。', '',
              '## 静态类别、类别塌缩与方向差异', '',
              table(['方向', '方法', 'LR', '目标坐/站/躺召回均值%', '任一类别召回<5%的运行数/3'],
                    [[NAMES[a['direction']], a['method'], a['strategy'],
                      '/'.join(f"{100*mean(r[f'target_recall_{c}_50'] for r in rows if (r['direction'],r['method'],r['strategy'])==(a['direction'],a['method'],a['strategy'])):.2f}" for c in ['sitting','standing','lying']),
                      sum(any(r[f'target_recall_{c}_50'] < .05 for c in labels) for r in rows if (r['direction'],r['method'],r['strategy'])==(a['direction'],a['method'],a['strategy']))] for a in aggregates]), '',
              '每类真实计数、指标、逐受试者结果均在target_results/；target_confusions.csv为6个事前别名的原始计数，别名可能指向同一权重，不能当独立评测样本。'
              'curves/中两方向各含12个模型的最终混淆矩阵，不隐藏失败种子。', '',
              '## 历史G3与本轮前20轮的数值一致性', '',
              table(['方向', '方法', '新前20轮最佳−旧G3源F1(pp)，7/17/27'],
                    [[NAMES[d], m.upper(), '/'.join(f"{r['source20_minus_historical_pp']:+.3f}" for r in rows if (r['direction'],r['method'],r['strategy'])==(d,m,'constant'))]
                     for d in NAMES for m in ['erm','sdmix']]), '',
              '本轮为Windows/Python3.13.3，历史正式run为Linux/Python3.13.7；依赖版本和算法保持一致不代表不同CPU后端逐位一致。'
              '因此不把新结果减历史目标分数作为训练预算的单因素收益；主要比较采用新运行内部配对。', '',
              '### 目标NPZ容器指纹差异已定位', '',
              '本轮导出的两个NPZ文件SHA与历史G3不同。检查ZIP中心目录后，**只在内存中把4个成员的ZIP创建系统标志从Windows(0)改为Unix(3)，就分别得到与历史G3完全相同的整个NPZ SHA256**。'
              '因此差异仅为容器的操作系统标志，信号、标签、受试者标识、数组顺序和其余文件字节相同。'
              '原输入文件没有改写，也没有重新评测。证据见target_container_diagnosis.json，复查入口diagnose_container.py。', '',
              '## 完整性与限制', '',
              '- 原始训练目标：ERM普通CE；SDMix保持原语义半径与large-margin损失，可能负值。验证CE是新增统一诊断，不反向传播、不改变模型选择。',
              '- 全部运行记录实际LR：1–25轮两组同0.001，26–50轮Step组0.0001、恒定组0.001；无warmup、无early stopping。',
              '- 每轮保存模型、Adam、scheduler、Python/NumPy/Torch与混合/顺序RNG；源验证只按Macro-F1首次最高选点。',
              '- 保存完整日志、配置、每轮CSV/JSONL、全部权重和SHA；工程失败及限制见engineering_notes.md；没有删除失败实验。',
              '- 训练源码SHA与方案冻结；所有历史受保护文件在最终逐项比对。Git HEAD未作为已提交的新训练代码冒充，新增入口用独立文件SHA定位。',
              '- 本轮不更新报告、PPT或个人包；不研究其他模型或数据，不自动进入100/150轮。',
              '- 只有三个种子、同一源验证组；源最佳提高与目标提高不能确证因果或泛化到新设备。已观察目标仅供预定结果描述。', '',
              '## 是否继续100/150轮', '',
              '建议仅依据事前固定的源域规则，**不读取目标指标决定下一轮**。详细判据与各组结果见recommendation.md和source_only_recommendation_gate.csv。'
              '即使某组满足，也只可提出新申请，不能在本轮自动继续。', '']
    if (HERE/'verification_final.json').exists():
        verified=read(HERE/'verification_final.json')
        lines += ['## 最终验收', '',
                  f"[verification_final.json](verification_final.json)：{verified['status']}。逐一安全加载1,200份权重、重算张量SHA及源/目标指标；"
                  f"确认60,600次更新，{verified['existing_files_unchanged']}个既有文件字节未变。"
                  '保留1次零更新初始化失败，补记1个由已冻结完整result证明的完成事件；详情见engineering_notes.md。'
                  '训练、冻结、统一评测时间顺序已核实，未启动后续训练。', '']
    (HERE / 'audit.md').write_text('\n'.join(lines), encoding='utf-8')
    text = ['# 100/150 Epoch建议：源域事前门禁', '',
            '本文件的门禁计算只使用源验证F1、源静态类别召回与最后10轮源趋势。目标结果不参与建议。', '',
            '事前条件必须同时满足：三种子平均best50−best20源F1≥1pp；至少2/3种子改善；'
            '源验证坐/站/躺任一类平均召回不下降超过5pp；三种子41–50轮的9间隔线性拟合源F1变化均≥0.5pp。', '',
            table(['方向', '方法', 'LR', '源F1增量pp', '改善种子', '最差静态召回变化pp', '末10轮三种子均仍改善', '通过'],
                  [[NAMES[r['direction']], r['method'], r['strategy'], f"{r['source_gain_mean_pp']:.3f}",
                    r['seeds_improved'], f"{r['worst_source_static_recall_change_pp']:.3f}", r['all3_seeds_still_improving_last10'],
                    r['source_only_gate_pass']] for r in recommendations]), '',
            ('所有组均未通过完整门禁；不建议延长到100或150轮。' if not any(r['source_only_gate_pass'] for r in recommendations)
             else '部分组满足源域筛查条件，可以讨论独立100轮协议；仍须新批准，不自动执行，更不直接启动150轮。'), '',
            '最佳源验证分数随候选轮次数增加具有选择机会优势；这不是独立验证收益。'
            '150轮缺乏本轮之外的独立预算证据。实验已完成并停止，不扩大搜索。', '']
    (HERE / 'recommendation.md').write_text('\n'.join(text), encoding='utf-8')


if __name__ == '__main__':
    data = summarize()
    plots(data[0], data[1], data[4])
    reports(data[1], data[2], data[3], data[5])
    print('SUMMARIZED: all24, 1200 epochs, all seed/paired metrics and figures')
