"""Stage C aggregation and paired subject bootstrap.

Reads real target result JSONs produced by `src.training.predict` (CNN) or
the RF target evaluator. It never reads target features/labels directly; it
only aggregates saved predictions.

Estimand note: the bootstrap in `comparisons_for` averages Macro-F1 within
each target subject over the fixed seed set, then treats subjects as the
independent unit. The resulting difference/CI is an **equal-weight subject
mean difference**, not a confidence interval for the pooled-window Macro-F1
in the main table, and it does not include seed-to-seed variance.

Expected layout:

    <raw-root>/cnn/<direction>/<method>/<seed>.json
    <raw-root>/rf/<direction>/<method>/<seed>.json

Each JSON must contain `overall` (or `best.metrics` for pilot dry runs)
and `subjects` (or `by_subject` / `by_source_subject` for pilot dry runs).

Run:

    python -m analysis.statistics --raw-root artifacts/results/raw \
        --out artifacts/results/summary/statistics.json \
        --csv artifacts/results/summary/metrics.csv \
        --selected uci_har_to_pamap2=sdmix_ab,pamap2_to_uci_har=sdmix_a
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

METRICS = ('macro_f1', 'balanced_accuracy', 'accuracy')
DEFAULT_METHODS = ('erm', 'mixup', 'semantic_mixup', 'margin_mixup',
                   'sdmix', 'sdmix_a', 'sdmix_b', 'sdmix_ab', 'coral')


def load_run(path):
    row = json.loads(Path(path).read_text(encoding='utf-8'))
    status = row.get('status')
    if status not in (None, 'PASS'):
        raise ValueError(f'Non-PASS result: {path} status={status}')
    overall = row.get('overall')
    if overall is None:
        overall = row.get('best', {}).get('metrics') or row.get('metrics')
    subjects = row.get('subjects') or row.get('by_subject') or row.get('by_source_subject')
    if not isinstance(overall, dict) or not isinstance(subjects, dict) or not subjects:
        raise ValueError(f'Missing overall/subjects in {path}')
    return row, overall, subjects


def mean_sd(values):
    values = [float(value) for value in values]
    if not values:
        raise ValueError('Empty metric list')
    return {'mean': float(np.mean(values)),
            'sample_sd': float(np.std(values, ddof=1)) if len(values) > 1 else None,
            'values': values}


def collect(raw_root, kind, direction, method, seeds):
    rows, overalls, subjects = [], [], []
    for seed in seeds:
        path = Path(raw_root) / kind / direction / method / f'{seed}.json'
        if not path.exists():
            raise FileNotFoundError(f'Missing expected result: {path}')
        row, overall, by_subject = load_run(path)
        if row.get('direction') not in (None, direction):
            raise ValueError(f'Direction mismatch in {path}')
        if row.get('method') not in (None, method):
            raise ValueError(f'Method mismatch in {path}')
        if row.get('seed') not in (None, seed):
            raise ValueError(f'Seed mismatch in {path}')
        rows.append(row); overalls.append(overall); subjects.append(by_subject)
    subject_sets = [set(by.keys()) for by in subjects]
    if any(item != subject_sets[0] for item in subject_sets):
        raise ValueError(f'Subject sets differ across seeds: {direction}/{method}')
    names = sorted(subject_sets[0])
    subject_seed_average = {
        name: {metric: float(np.mean([by[name][metric] for by in subjects]))
               for metric in METRICS}
        for name in names
    }
    return {
        'direction': direction, 'method': method, 'seeds': seeds,
        'n_seeds': len(seeds), 'n_subjects': len(names),
        'seed_summary': {metric: mean_sd([row[metric] for row in overalls])
                         for metric in METRICS},
        'subject_mean': {metric: mean_sd([subject_seed_average[name][metric]
                                          for name in names])
                         for metric in METRICS},
        'subject_seed_average': subject_seed_average,
        'per_class': per_class(overalls),
        'confusion': confusion(overalls),
    }


def per_class(overalls):
    result = {}
    classes = overalls[0].get('classes', {})
    for name in classes:
        result[name] = {}
        for field in ('precision', 'recall', 'f1', 'support'):
            values = [row['classes'][name][field] for row in overalls]
            result[name][field] = mean_sd(values)
    return result


def confusion(overalls):
    matrix = np.sum([np.asarray(row['confusion'], dtype=np.float64) for row in overalls], axis=0)
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums > 0)
    return {'counts': matrix.astype(int).tolist(), 'row_normalized': normalized.tolist()}


def paired_bootstrap(a, b, n_bootstrap=10000, seed=20261204):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError('Paired bootstrap needs two non-empty aligned arrays')
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, a.size, size=(n_bootstrap, a.size))
    differences = (a[indices] - b[indices]).mean(axis=1)
    return {'point_estimate': float(np.mean(a - b)),
            'ci_low': float(np.percentile(differences, 2.5)),
            'ci_high': float(np.percentile(differences, 97.5)),
            'n_bootstrap': n_bootstrap, 'bootstrap_seed': seed,
            'n_subjects': int(a.size)}


def comparisons_for(records, direction, selected, requested, n_bootstrap, bootstrap_seed):
    result = {}
    if direction not in selected:
        raise KeyError(f'No selected extension declared for direction {direction}')
    by_method = {record['method']: record for record in records[direction].values()}
    for first, second in requested:
        if first == 'selected_extension':
            first = selected[direction]
        if first not in by_method or second not in by_method:
            raise KeyError(f'Comparison methods missing for {direction}: {first}, {second}')
        a = by_method[first]['subject_seed_average']
        b = by_method[second]['subject_seed_average']
        names = sorted(set(a) & set(b))
        for metric in ('macro_f1', 'balanced_accuracy'):
            first_values = by_method[first]['seed_summary'][metric]['values']
            second_values = by_method[second]['seed_summary'][metric]['values']
            pooled = (float(np.mean(np.asarray(first_values) - np.asarray(second_values)))
                      if len(first_values) == len(second_values) else None)
            result[f'{first} - {second} / {metric}'] = {
                'direction': direction, 'metric': metric,
                'subjects': names,
                'estimand': 'equal_weight_subject_mean_difference',
                'subject_value': f'{metric} averaged over the fixed seed set',
                'pooled_window_seed_mean_difference': pooled,
                'pooled_window_note': ('mean over seeds of the pooled-window difference; '
                                       'this is the main-table-style difference, not the '
                                       'subject-bootstrap target'),
                'seed_variance_in_ci': False,
                **paired_bootstrap([a[name][metric] for name in names],
                                   [b[name][metric] for name in names],
                                   n_bootstrap, bootstrap_seed),
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-root', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--csv', type=Path)
    parser.add_argument('--kind', default='cnn', choices=('cnn', 'rf'))
    parser.add_argument('--seeds', default='7,17,27')
    parser.add_argument('--methods', default=','.join(DEFAULT_METHODS))
    parser.add_argument('--selected', default='uci_har_to_pamap2=sdmix_ab,pamap2_to_uci_har=sdmix_a')
    parser.add_argument('--comparisons', default='sdmix=mixup,selected_extension=sdmix')
    parser.add_argument('--bootstrap', type=int, default=10000)
    parser.add_argument('--bootstrap-seed', type=int, default=20261204)
    args = parser.parse_args()

    seeds = [int(value) for value in args.seeds.split(',')]
    methods = [value for value in args.methods.split(',') if value]
    selected = dict(item.split('=') for item in args.selected.split(','))
    requested = [tuple(item.split('=')) for item in args.comparisons.split(',') if item]
    if any(len(pair) != 2 for pair in requested):
        raise ValueError('Comparisons must be METHOD=METHOD pairs')

    directions = sorted(path.name for path in (args.raw_root / args.kind).iterdir()
                        if path.is_dir())
    if not directions:
        raise FileNotFoundError(f'No direction directories under {args.raw_root / args.kind}')

    records, comparisons = {}, {}
    for direction in directions:
        records[direction] = {}
        for method in methods:
            record = collect(args.raw_root, args.kind, direction, method, seeds)
            records[direction][method] = record
        comparisons.update(comparisons_for(records, direction, selected, requested,
                                           args.bootstrap, args.bootstrap_seed))

    output = {
        'status': 'PASS',
        'scope': 'final target evaluation aggregation; no target-based selection',
        'raw_root': str(args.raw_root), 'kind': args.kind,
        'seeds': seeds, 'methods': methods, 'selected_extension': selected,
        'directions': records, 'comparisons': comparisons,
        'bootstrap': {'n': args.bootstrap, 'seed': args.bootstrap_seed,
                      'unit': 'target subjects; each subject averaged over seeds'},
        'comparison_estimand': {
            'unit': 'target subject',
            'subject_value': 'Macro-F1 averaged over the fixed seed set',
            'seed_variance_in_ci': False,
            'pooled_window_difference_reported_separately': True,
            'note': ('Subject-equal differences/CI are not a confidence interval for the '
                     'pooled-window Macro-F1 in the main table.'),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['direction', 'method', 'metric', 'seed_mean', 'seed_sd',
                             'subject_mean', 'subject_sd', 'n_seeds', 'n_subjects'])
            for direction in directions:
                for method in methods:
                    record = records[direction][method]
                    for metric in METRICS:
                        writer.writerow([direction, method, metric,
                                         record['seed_summary'][metric]['mean'],
                                         record['seed_summary'][metric]['sample_sd'],
                                         record['subject_mean'][metric]['mean'],
                                         record['subject_mean'][metric]['sample_sd'],
                                         record['n_seeds'], record['n_subjects']])
    print(f'wrote {args.out} (directions={directions}, methods={len(methods)}, seeds={seeds})')


if __name__ == '__main__':
    main()
