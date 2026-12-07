"""Collect source, target, per-class, subject and resource tables.

Reads only real JSON files produced by the frozen training and evaluation
entries. It does not read target features or labels directly.

Run after the formal evaluate job:

    python -m analysis.collect \
        --train-root artifacts/results/checkpoints/g2_v1 \
        --raw-root artifacts/results/raw \
        --summary-root artifacts/results/summary \
        --out artifacts/results/summary/formal_summary.json \
        --run-id 47784913469
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

METRICS = ('macro_f1', 'balanced_accuracy', 'accuracy')


def mean_sd(values):
    values = [float(value) for value in values]
    return {'mean': float(np.mean(values)),
            'sample_sd': float(np.std(values, ddof=1)) if len(values) > 1 else None,
            'values': values}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def source_summary(train_root, direction, methods, seeds):
    result = {}
    for method in methods:
        rows = [read(Path(train_root) / direction / method / str(seed) / 'result.json')
                for seed in seeds]
        result[method] = {
            'seeds': seeds,
            'seed_summary': {metric: mean_sd([row['best']['metrics'][metric] for row in rows])
                             for metric in METRICS},
            'best_epochs': [row['best']['epoch'] for row in rows],
            'resource': {
                'parameters': rows[0]['resource']['parameters'],
                'checkpoint_bytes': rows[0]['resource']['checkpoint_bytes'],
                'training_seconds': mean_sd([row['resource']['training_seconds'] for row in rows]),
                'batch_inference_us_per_window': mean_sd(
                    [row['resource']['batch_inference_us_per_window'] for row in rows]),
            },
            'normalization': rows[0]['normalization'],
            'config_sha256': rows[0]['config_sha256'],
            'provenance_commit': rows[0]['provenance']['commit'],
            'working_tree_dirty': rows[0]['provenance']['working_tree_dirty'],
        }
    return result


def target_summary(stats, direction, methods):
    result = {}
    for method in methods:
        rec = stats['directions'][direction][method]
        subject_f1 = [row['macro_f1'] for row in rec['subject_seed_average'].values()]
        counts = np.asarray(rec['confusion']['counts'], dtype=np.float64)
        predicted = counts.sum(axis=0)
        result[method] = {
            'seed_summary': rec['seed_summary'],
            'subject_mean': rec['subject_mean'],
            'subject_f1': {'min': float(np.min(subject_f1)),
                           'median': float(np.median(subject_f1)),
                           'max': float(np.max(subject_f1)),
                           'values': subject_f1},
            'per_class': rec['per_class'],
            'confusion_counts': rec['confusion']['counts'],
            'confusion_row_normalized': rec['confusion']['row_normalized'],
            'predicted_distribution': (predicted / predicted.sum()).tolist(),
            'n_seeds': rec['n_seeds'],
            'n_subjects': rec['n_subjects'],
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-root', required=True, type=Path)
    parser.add_argument('--raw-root', required=True, type=Path)
    parser.add_argument('--summary-root', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--run-id', default='UNKNOWN')
    parser.add_argument('--seeds', default='7,17,27')
    parser.add_argument('--methods', default='erm,mixup,semantic_mixup,margin_mixup,sdmix,sdmix_a,sdmix_b,sdmix_ab,coral')
    args = parser.parse_args()

    seeds = [int(value) for value in args.seeds.split(',')]
    methods = [value for value in args.methods.split(',') if value]
    stats = read(args.summary_root / 'statistics_cnn.json')
    rf_stats = read(args.summary_root / 'statistics_rf.json')
    directions = sorted(stats['directions'])
    manifests = {path.stem.replace('target_manifest_', ''): read(path)
                 for path in (args.summary_root).glob('target_manifest_*.json')}

    output = {'run_id': args.run_id, 'seeds': seeds, 'methods': methods,
              'selected_extension': stats.get('selected_extension'),
              'directions': {}, 'rf': {}, 'target_manifests': manifests,
              'comparisons': stats.get('comparisons', {}), 'notes': []}

    for direction in directions:
        source = source_summary(args.train_root, direction, methods, seeds)
        target = target_summary(stats, direction, methods)
        for method in methods:
            target[method]['source_validation'] = source[method]['seed_summary']
            target[method]['source_target_drop_macro_f1'] = (
                target[method]['seed_summary']['macro_f1']['mean'] -
                source[method]['seed_summary']['macro_f1']['mean'])
        output['directions'][direction] = {'source_validation': source, 'target': target}

    rf_rows = {}
    for direction in sorted(rf_stats['directions']):
        rec = rf_stats['directions'][direction]['random_forest']
        stage_a = read(Path('artifacts/baselines/stage_a_rf_v1') / f'{direction}.json')
        raw = read(args.raw_root / 'rf' / direction / 'random_forest' / f'{seeds[0]}.json')
        rf_rows[direction] = {
            'target': {
                'seed_summary': rec['seed_summary'],
                'subject_mean': rec['subject_mean'],
                'per_class': rec['per_class'],
                'confusion_counts': rec['confusion']['counts'],
                'confusion_row_normalized': rec['confusion']['row_normalized'],
                'n_seeds': rec['n_seeds'], 'n_subjects': rec['n_subjects'],
            },
            'source_outer': stage_a['outer']['summary'],
            'selected_candidate': stage_a['selected'],
            'resource': raw['resource'],
            'target_bundle': raw['target_bundle'],
            'normalization': raw['normalization'],
        }
    output['rf'] = rf_rows

    if any(not np.isfinite(v['target'][m]['seed_summary']['macro_f1']['mean'])
           for v in output['directions'].values() for m in methods):
        raise ValueError('Non-finite target metric')
    if any(v['target'][m]['n_seeds'] != len(seeds) for v in output['directions'].values() for m in methods):
        raise ValueError('Missing seeds in target results')
    output['notes'].append('Target metrics are final-test measurements; no target-based selection or tuning.')
    output['notes'].append('Source and target columns come from the same formal run and the same direction job.')

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    with (args.out.parent / 'table_main.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['direction', 'method', 'source_macro_f1_mean', 'source_macro_f1_sd',
                         'target_macro_f1_mean', 'target_macro_f1_sd', 'target_balanced_accuracy_mean',
                         'target_accuracy_mean', 'target_subject_macro_f1_mean', 'drop_macro_f1'])
        for direction in directions:
            for method in methods:
                src = output['directions'][direction]['source_validation'][method]['seed_summary']
                tgt = output['directions'][direction]['target'][method]
                writer.writerow([direction, method, src['macro_f1']['mean'], src['macro_f1']['sample_sd'],
                                 tgt['seed_summary']['macro_f1']['mean'], tgt['seed_summary']['macro_f1']['sample_sd'],
                                 tgt['seed_summary']['balanced_accuracy']['mean'],
                                 tgt['seed_summary']['accuracy']['mean'],
                                 tgt['subject_mean']['macro_f1']['mean'],
                                 tgt['source_target_drop_macro_f1']])

    with (args.out.parent / 'table_per_class.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['direction', 'method', 'class', 'f1_mean', 'f1_sd', 'recall_mean', 'precision_mean', 'support_mean'])
        for direction in directions:
            for method in methods:
                for name, values in output['directions'][direction]['target'][method]['per_class'].items():
                    writer.writerow([direction, method, name,
                                     values['f1']['mean'], values['f1']['sample_sd'],
                                     values['recall']['mean'], values['precision']['mean'],
                                     values['support']['mean']])

    with (args.out.parent / 'table_subjects.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['direction', 'method', 'subject', 'macro_f1_seed_mean'])
        for direction in directions:
            for method in methods:
                subjects = stats['directions'][direction][method]['subject_seed_average']
                for subject, values in sorted(subjects.items()):
                    writer.writerow([direction, method, subject, values['macro_f1']])

    with (args.out.parent / 'table_resources.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['direction', 'method', 'parameters', 'checkpoint_bytes', 'training_seconds_mean',
                         'training_seconds_sd', 'inference_us_per_window_mean'])
        for direction in directions:
            for method in methods:
                res = output['directions'][direction]['source_validation'][method]['resource']
                writer.writerow([direction, method, res['parameters'], res['checkpoint_bytes'],
                                 res['training_seconds']['mean'], res['training_seconds']['sample_sd'],
                                 res['batch_inference_us_per_window']['mean']])

    with (args.out.parent / 'table_predictions.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['direction', 'method', 'class_index', 'predicted_fraction'])
        for direction in directions:
            for method in methods:
                for index, value in enumerate(output['directions'][direction]['target'][method]['predicted_distribution']):
                    writer.writerow([direction, method, index, value])

    with (args.out.parent / 'table_comparisons.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['direction', 'comparison', 'metric', 'pooled_window_seed_mean_difference',
                         'subject_equal_point_estimate', 'subject_bootstrap_ci_low',
                         'subject_bootstrap_ci_high', 'n_subjects', 'estimand', 'seed_variance_in_ci'])
        for key, row in output['comparisons'].items():
            writer.writerow([row['direction'], key, row['metric'],
                             row.get('pooled_window_seed_mean_difference'),
                             row['point_estimate'], row['ci_low'], row['ci_high'],
                             row['n_subjects'], row.get('estimand'),
                             row.get('seed_variance_in_ci')])

    print(f'wrote {args.out} and six tables under {args.out.parent}')


if __name__ == '__main__':
    main()
