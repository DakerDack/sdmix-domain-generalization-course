"""Offline G3 log audit. Reads JSON/code only; never imports project training code."""

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics as st
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PLAN = json.loads((HERE / 'plan.json').read_text(encoding='utf-8'))
SOURCE = ROOT / PLAN['source_root']
LABELS = {'erm': 'ERM', 'mixup': 'Mixup', 'semantic_mixup': 'Semantic',
          'margin_mixup': 'Margin', 'sdmix': 'SDMix', 'sdmix_a': 'SDMix-A',
          'sdmix_b': 'SDMix-B', 'sdmix_ab': 'SDMix-A+B', 'coral': 'Source CORAL'}
DIRS = {'uci_har_to_pamap2': 'UCI-HAR -> PAMAP2',
        'pamap2_to_uci_har': 'PAMAP2 -> UCI-HAR'}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def write_csv(name, rows):
    with (HERE / name).open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def slope(values):
    center = (len(values) - 1) / 2
    return sum((i - center) * y for i, y in enumerate(values)) / sum(
        (i - center) ** 2 for i in range(len(values)))


def classify(f1, loss, threshold=0.005):
    gain = st.mean(f1[3:]) - st.mean(f1[:3])
    fitted = 5 * slope(f1)
    drop = (st.mean(loss[:3]) - st.mean(loss[3:])) / max(abs(st.mean(loss[:3])), 1e-12)
    if (gain >= threshold and fitted >= threshold and f1[-1] > f1[0]
            and sum(b > a for a, b in zip(f1, f1[1:])) >= 3):
        return 'A'
    # Caller supplies best-to-final gap separately for the C rule.
    return gain, fitted, drop


def categorize(f1, loss, best, threshold=0.005):
    result = classify(f1, loss, threshold)
    if result == 'A':
        return 'A'
    gain, fitted, drop = result
    if (drop >= 0.02 and gain <= -threshold and fitted <= -threshold
            and best - f1[-1] >= 0.01):
        return 'C'
    if abs(gain) < threshold and abs(fitted) < threshold and max(f1) - min(f1) <= 0.02:
        return 'B'
    return 'INCONCLUSIVE'


def recompute(cm):
    support = [sum(row) for row in cm]
    predicted = [sum(row[i] for row in cm) for i in range(len(cm))]
    f1 = [2 * cm[i][i] / (support[i] + predicted[i])
          if support[i] + predicted[i] else 0 for i in range(len(cm))]
    recall = [cm[i][i] / support[i] for i in range(len(cm)) if support[i]]
    return st.mean(f1), st.mean(recall), sum(cm[i][i] for i in range(len(cm))) / sum(support)


def collect():
    release = json.loads((ROOT / 'configs/experiments/stage_b_final.v2.approved.json').read_text(encoding='utf-8'))
    assert digest(ROOT / 'configs/experiments/stage_b_final.v2.approved.json') == '9e95c468cdecf7e0ee3ba80af5309fa8d5b4ab24ccdc6131355cbb430a526264'
    archived = SOURCE.parent
    checked = 0
    for line in (archived / 'evidence.sha256').read_text(encoding='utf-8').splitlines():
        expected, relative = line.split(maxsplit=1)
        assert digest(archived / relative.strip()) == expected, relative
        checked += 1
    metrics, summaries, inventory, histories = [], [], [], {}
    for direction in PLAN['directions']:
        for method in PLAN['methods']:
            for seed in PLAN['seeds']:
                path = SOURCE / direction / method / str(seed) / 'result.json'
                run = json.loads(path.read_text(encoding='utf-8'))
                history = run['history']
                assert run['config'] == release['training_config']
                assert run['config_sha256'] == hashlib.sha256(json.dumps(run['config'], sort_keys=True).encode()).hexdigest()
                assert run['status'] == 'PASS' and run['target_accessed'] is False
                assert set(run['normalization']['fit_subjects']).isdisjoint(run['by_source_subject'])
                assert (run['direction'], run['method'], run['seed']) == (direction, method, seed)
                assert [h['epoch'] for h in history] == list(range(1, 21))
                for code in run['provenance']['code']:
                    assert digest(ROOT / code['path']) == code['sha256'], code['path']
                f1 = [h['source_validation']['macro_f1'] for h in history]
                loss = [h['mean_loss'] for h in history]
                assert all(math.isfinite(v) for v in f1 + loss)
                best_epoch = f1.index(max(f1)) + 1
                assert run['best']['epoch'] == best_epoch
                assert run['best']['metrics'] == history[best_epoch - 1]['source_validation']
                # Read only model lineage metadata, never target scores.
                target_path = archived / 'targets/cnn' / direction / method / f'{seed}.json'
                target = json.loads(target_path.read_text(encoding='utf-8'))
                assert target['checkpoint']['sha256'] == run['checkpoint_sha256']
                assert target['selected_source_epoch'] == best_epoch
                new_best, saves = -math.inf, []
                for i, h in enumerate(history):
                    sv = h['source_validation']
                    recalculated = recompute(sv['confusion'])
                    for key, value in zip(('macro_f1', 'balanced_accuracy', 'accuracy'), recalculated):
                        assert abs(value - sv[key]) < 1e-12, (path, i, key)
                    assert sum(map(sum, sv['confusion'])) == sv['windows'] == run['source_summary']['validation_shape'][0]
                    better = f1[i] > new_best
                    if better:
                        new_best = f1[i]
                        saves.append(i + 1)
                    metrics.append({
                        'direction': direction, 'method': method, 'seed': seed, 'epoch': i + 1,
                        'training_loss': loss[i], 'training_loss_definition': 'arithmetic_mean_of_batch_objectives',
                        'validation_loss': None, 'validation_loss_status': 'NOT_LOGGED',
                        'validation_macro_f1': f1[i], 'validation_balanced_accuracy': sv['balanced_accuracy'],
                        'validation_accuracy': sv['accuracy'], 'elapsed_s': h['elapsed_s'],
                        'learning_rate_logged': None, 'learning_rate_status': 'NOT_LOGGED',
                        'learning_rate_code_verified': run['config']['learning_rate'],
                        'checkpoint_save_expected_from_rule': better,
                        'checkpoint_save_status': 'INFERRED_FROM_STRICT_RECORD_HIGH_RULE_NOT_FILE_EVENT_LOG',
                        'selected_best_epoch': best_epoch,
                        'coral_classification_loss': h.get('mean_classification_loss'),
                        'coral_penalty': h.get('mean_coral_penalty'),
                        'optimizer_steps_logged': h.get('optimizer_steps'),
                        'source_result': path.relative_to(ROOT).as_posix(),
                        'source_history_pointer': f'/history/{i}', 'source_result_sha256': digest(path)})
                late_f1, late_loss = f1[14:], loss[14:]
                gain = st.mean(late_f1[3:]) - st.mean(late_f1[:3])
                loss_rel = (st.mean(late_loss[:3]) - st.mean(late_loss[3:])) / max(abs(st.mean(late_loss[:3])), 1e-12)
                summary = {
                    'direction': direction, 'method': method, 'seed': seed, 'epochs_observed': 20,
                    'best_epoch': best_epoch, 'best_validation_macro_f1': max(f1),
                    'epoch15_f1': f1[14], 'epoch20_f1': f1[-1],
                    'epoch20_minus_epoch15_f1_pp': 100 * (f1[-1] - f1[14]),
                    'block18_20_minus15_17_f1_pp': 100 * gain,
                    'late_f1_slope_pp_per_epoch': 100 * slope(late_f1),
                    'late_f1_fitted5interval_change_pp': 500 * slope(late_f1),
                    'late_f1_range_pp': 100 * (max(late_f1) - min(late_f1)),
                    'late_positive_f1_steps': sum(b > a for a, b in zip(late_f1, late_f1[1:])),
                    'best_minus_epoch20_f1_pp': 100 * (max(f1) - f1[-1]),
                    'epoch15_training_loss': loss[14], 'epoch20_training_loss': loss[-1],
                    'late_loss_slope_per_epoch': slope(late_loss),
                    'late_training_loss_relative_drop': loss_rel,
                    'category': categorize(late_f1, late_loss, max(f1)),
                    'category_threshold_0_25pp': categorize(late_f1, late_loss, max(f1), 0.0025),
                    'category_threshold_1pp': categorize(late_f1, late_loss, max(f1), 0.01),
                    'validation_loss_status': 'NOT_LOGGED',
                    'checkpoint_save_epochs_inferred': ';'.join(map(str, saves)),
                    'checkpoint_sha256_recorded': run['checkpoint_sha256'],
                    'checkpoint_link_to_formal_target_metadata': 'MATCH',
                    'source_result': path.relative_to(ROOT).as_posix(),
                    'source_result_sha256': digest(path)}
                summaries.append(summary)
                inventory.append({'path': path.relative_to(ROOT).as_posix(), 'sha256': digest(path),
                                  'checkpoint_path_recorded': target['checkpoint']['path'],
                                  'checkpoint_sha256_recorded': run['checkpoint_sha256'],
                                  'checkpoint_file_at_recorded_local_path_exists': (ROOT / target['checkpoint']['path']).is_file(),
                                  'target_metadata': target_path.relative_to(ROOT).as_posix(),
                                  'target_metadata_sha256': digest(target_path),
                                  'recorded_training_commit': run['provenance']['commit']})
                histories[direction, method, seed] = history
    assert len(list(SOURCE.glob('*/*/*/result.json'))) == len(summaries) == 54
    write_csv('metrics.csv', metrics)
    write_csv('summary.csv', summaries)
    write_csv('checkpoint_inventory.csv', inventory)
    write_csv('late_epochs.csv', [r for r in metrics if r['epoch'] >= 15])
    write_json(HERE / 'evidence_checks.json', {
        'archive_manifest_entries_verified': checked, 'source_runs': 54, 'epochs': len(metrics),
        'confusion_matrices_recomputed': 1080, 'best_epochs_recomputed': 54,
        'source_train_validation_subject_sets_disjoint': 54,
        'checkpoint_metadata_links_verified': 54, 'code_hashes_match_recorded': True,
        'missing_validation_loss_epochs': 1080, 'missing_logged_lr_epochs': 1080,
        'logged_checkpoint_write_events': 0,
        'source_training_commits_recorded': sorted({r['recorded_training_commit'] for r in inventory}),
        'documented_run_head': 'e581eda97bb290f7b8e111dadfd97c1563233645',
        'documented_run_head_training_code_sha256': hashlib.sha256(subprocess.check_output(
            ['git', 'show', 'e581eda97bb290f7b8e111dadfd97c1563233645:src/training/run.py'], cwd=ROOT)).hexdigest(),
        'training_ran': False, 'model_inference_ran': False, 'raw_sensor_data_opened': False,
        'target_scores_used_in_classification': False})
    return histories, summaries


def aggregate(histories, summaries):
    curves, methods = [], []
    for direction in PLAN['directions']:
        for method in PLAN['methods']:
            group = [s for s in summaries if s['direction'] == direction and s['method'] == method]
            votes = {c: sum(s['category'] == c for s in group) for c in ['A', 'B', 'C', 'INCONCLUSIVE']}
            category = next((c for c in ['A', 'B', 'C'] if votes[c] >= 2), 'MIXED')
            methods.append({
                'direction': direction, 'method': method, 'category_majority': category,
                'seed7_category': group[0]['category'], 'seed17_category': group[1]['category'],
                'seed27_category': group[2]['category'], 'best_epochs': ';'.join(str(s['best_epoch']) for s in group),
                'late_f1_block_change_mean_pp': st.mean(s['block18_20_minus15_17_f1_pp'] for s in group),
                'late_f1_block_change_sd_pp': st.stdev(s['block18_20_minus15_17_f1_pp'] for s in group),
                'late_f1_slope_mean_pp_per_epoch': st.mean(s['late_f1_slope_pp_per_epoch'] for s in group),
                'late_loss_relative_drop_mean': st.mean(s['late_training_loss_relative_drop'] for s in group),
                'seed_consistency': '3/3' if len({s['category'] for s in group}) == 1 else 'MIXED',
                'best_f1_mean': st.mean(s['best_validation_macro_f1'] for s in group),
                'epoch20_f1_mean': st.mean(s['epoch20_f1'] for s in group)})
            for e in range(20):
                for key in ['training_loss', 'validation_macro_f1', 'validation_loss']:
                    if key == 'validation_loss':
                        values = []
                    else:
                        values = [histories[direction, method, seed][e]['mean_loss'] if key == 'training_loss'
                                  else histories[direction, method, seed][e]['source_validation']['macro_f1']
                                  for seed in PLAN['seeds']]
                    curves.append({'direction': direction, 'method': method, 'epoch': e + 1, 'metric': key,
                                   'n': len(values), 'mean': st.mean(values) if values else None,
                                   'sample_sd': st.stdev(values) if values else None,
                                   'min': min(values) if values else None, 'max': max(values) if values else None})
    write_csv('curve_statistics.csv', curves)
    write_csv('method_summary.csv', methods)
    return methods


def plot(histories, summaries):
    os.environ.setdefault('MPLCONFIGDIR', str(HERE / '.mplcache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    folder = HERE / 'curves'
    folder.mkdir(exist_ok=True)
    colors = ['#0072B2', '#D55E00', '#009E73']
    for direction in PLAN['directions']:
        for metric in ['training_loss', 'validation_macro_f1']:
            for late in [False, True]:
                fig, axs = plt.subplots(3, 3, figsize=(15, 11))
                for ax, method in zip(axs.flat, PLAN['methods']):
                    seed_values = []
                    for seed, color in zip(PLAN['seeds'], colors):
                        h = histories[direction, method, seed]
                        values = [row['mean_loss'] if metric == 'training_loss' else
                                  100 * row['source_validation']['macro_f1'] for row in h]
                        seed_values.append(values)
                        ax.plot(range(1, 21), values, color=color, lw=1, alpha=0.85,
                                marker='.' if late else None, markersize=5)
                        if metric == 'validation_macro_f1':
                            best = next(s['best_epoch'] for s in summaries if (s['direction'], s['method'], s['seed']) == (direction, method, seed))
                            if not late or best >= 15:
                                ax.plot(best, values[best - 1], '*', color=color, markersize=10)
                    means = [st.mean(v) for v in zip(*seed_values)]
                    low = [min(v) for v in zip(*seed_values)]
                    high = [max(v) for v in zip(*seed_values)]
                    ax.fill_between(range(1, 21), low, high, color='#777777', alpha=0.13)
                    ax.plot(range(1, 21), means, color='#202020', lw=2)
                    ax.axvspan(15, 20, color='#F0B44D', alpha=0.1)
                    ax.set_title(LABELS[method], weight='bold')
                    ax.set_xlim(15 if late else 1, 20)
                    ax.set_xticks(list(range(15, 21)) if late else [1, 5, 10, 15, 20])
                    ax.set_xlabel('Epoch')
                    ax.set_ylabel('Macro-F1 (%)' if metric == 'validation_macro_f1' else 'Training objective')
                    if metric == 'validation_macro_f1' and not late:
                        ax.set_ylim(0, 100)
                    if late:
                        visible = [v for values in seed_values for v in values[14:]]
                        pad = max((max(visible) - min(visible)) * 0.12,
                                  0.2 if metric == 'validation_macro_f1' else 0.0005)
                        ax.set_ylim(min(visible) - pad, max(visible) + pad)
                    ax.grid(alpha=0.2)
                handles = [Line2D([0], [0], color=c, lw=1.5, label=f'Seed {s}') for s, c in zip(PLAN['seeds'], colors)]
                handles.append(Line2D([0], [0], color='#202020', lw=2, label='Three-seed mean; shading = observed min-max'))
                if metric == 'validation_macro_f1':
                    handles.append(Line2D([0], [0], marker='*', color='gray', lw=0, label='Selected source checkpoint'))
                fig.legend(handles=handles, loc='lower center', ncol=3, fontsize=10)
                fig.suptitle(f"G3 | {DIRS[direction]} | {'Source-validation Macro-F1' if metric == 'validation_macro_f1' else 'Training loss (method-specific objective)'}" + (' | Epochs 15-20' if late else ''), fontsize=15)
                fig.text(0.5, 0.065, 'Real logged epoch values only. No smoothing / interpolation / target scores. Panel loss scales differ; do not rank methods by loss.', ha='center', fontsize=9)
                fig.tight_layout(rect=(0, 0.085, 1, 0.96))
                name = f'{direction}__{metric}' + ('__late' if late else '')
                for ext in ['png', 'pdf', 'svg']:
                    fig.savefig(folder / f'{name}.{ext}', dpi=170)
                plt.close(fig)
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.axis('off')
        ax.text(0.5, 0.75, f'{DIRS[direction]} | Validation loss', ha='center', fontsize=19, weight='bold')
        ax.text(0.5, 0.46, 'NOT LOGGED: all 9 methods x 3 seeds x 20 epochs', ha='center', fontsize=16, color='#96343B')
        ax.text(0.5, 0.2, 'No loss values are plotted. Confusion matrices / hard labels cannot recover CE loss.\nNo checkpoint inference or new data evaluation was performed.', ha='center', fontsize=12)
        for ext in ['png', 'pdf', 'svg']:
            fig.savefig(folder / f'{direction}__validation_loss_missing.{ext}', dpi=170, bbox_inches='tight')
        plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    for ax, direction in zip(axs, PLAN['directions']):
        ax.plot(range(1, 21), [0.001] * 20, '--', color='#0072B2', lw=2)
        ax.set_title(DIRS[direction])
        ax.set(xlabel='Epoch', ylabel='Nominal Adam learning rate', ylim=(0, 0.0012))
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.grid(alpha=0.2)
    fig.suptitle('CODE-VERIFIED CONSTANT LR (not a per-epoch LR log) | all methods / seeds')
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(folder / f'learning_rate_code_verified.{ext}', dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    histories, summaries = collect()
    methods = aggregate(histories, summaries)
    plot(histories, summaries)
    print('PASS: 54 runs, 1080 epochs extracted; 54 best epochs and model-lineage links verified')
    for row in methods:
        print(row['direction'], row['method'], row['seed7_category'], row['seed17_category'], row['seed27_category'],
              'delta_block_pp', round(row['late_f1_block_change_mean_pp'], 3), 'best', row['best_epochs'])
