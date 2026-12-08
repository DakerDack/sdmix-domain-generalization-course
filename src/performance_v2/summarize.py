"""Aggregate the complete fixed development matrix, including negative results."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.data.acquire import digest, write_json
from src.performance_v2.data import config


def select_candidate(rows, cfg):
    expected = {(m, c['id'], s) for m in cfg['modes'] for c in cfg['candidates'] for s in cfg['seeds']}
    if set(rows) != expected:
        raise ValueError('Complete preregistered 81-run matrix required; no selective omission')
    rules = cfg['selection']
    audit = []
    for candidate in rules['eligible']:
        directions = {}
        all_gains = []
        for mode, dataset in [('uci_only', 'pamap2'), ('pam_only', 'uci_har')]:
            metrics = [rows[mode, candidate, s]['validation'][dataset]['clean'] for s in cfg['seeds']]
            gains = [r['macro_f1'] - rows[mode, 'b0_sdmix', s]['validation'][dataset]['clean']['macro_f1']
                     for r, s in zip(metrics, cfg['seeds'])]
            all_gains.extend(gains)
            recall = {c: float(np.mean([r['classes'][c]['recall'] for r in metrics])) for c in cfg['labels']}
            directions[mode] = {'validation_dataset': dataset, 'seed_gains': gains,
                                'mean_gain': float(np.mean(gains)), 'positive_seeds': sum(g > 0 for g in gains),
                                'mean_class_recall': recall}
        pooled_gains = {d: float(np.mean([
            rows['pooled', candidate, s]['validation'][d]['clean']['macro_f1'] -
            rows['pooled', 'b0_sdmix', s]['validation'][d]['clean']['macro_f1'] for s in cfg['seeds']]))
                        for d in cfg['datasets']}
        checks = {
            'mean_gain': np.mean(all_gains) >= rules['minimum_mean_gain_over_b0_sdmix'],
            'each_direction_nonnegative': all(v['mean_gain'] >= rules['minimum_direction_mean_gain'] for v in directions.values()),
            'seed_stability': all(v['positive_seeds'] >= rules['minimum_positive_seeds_per_direction'] for v in directions.values()),
            'no_class_collapse': all(min(v['mean_class_recall'].values()) >= rules['minimum_mean_class_recall_each_direction'] for v in directions.values()),
            'pooled_clean_retained': min(pooled_gains.values()) >= -rules['maximum_pooled_clean_f1_drop_per_dataset']}
        audit.append({'candidate': candidate, 'directions': directions, 'pooled_gains': pooled_gains,
                      'mean_gain': float(np.mean(all_gains)), 'checks': {k: bool(v) for k, v in checks.items()},
                      'eligible': bool(all(checks.values()))})
    eligible = [r for r in audit if r['eligible']]
    selected = max(eligible, key=lambda r: r['mean_gain'])['candidate'] if eligible else None
    return {'selected': selected, 'development_status': 'DEVELOPMENT_QUALIFIED' if selected else 'DEVELOPMENT_FAILED',
            'candidate_audit': audit, 'holdout_status': 'HOLDOUT_NOT_OPENED'}


def aggregate(root, output):
    cfg = config()
    if output.exists():
        raise FileExistsError('Existing development summary preserved')
    rows, evidence = {}, []
    for mode in cfg['modes']:
        for candidate in cfg['candidates']:
            for seed in cfg['seeds']:
                path = root / mode / candidate['id'] / str(seed) / 'result.json'
                row = json.loads(path.read_text(encoding='utf-8'))
                if (row['status'] != 'PASS' or row['independent_holdout_accessed'] or
                        row['provenance']['working_tree_dirty'] or row['config'] != cfg or
                        row['candidate'] != candidate or row['mode'] != mode or row['seed'] != seed):
                    raise ValueError(f'Development evidence does not match clean fixed protocol: {path}')
                rows[mode, candidate['id'], seed] = row
                evidence.append(digest(path))
    commits = sorted({r['provenance']['commit'] for r in rows.values()})
    if len(commits) != 1:
        raise ValueError('All formal development runs must use the same clean scientific commit')
    selection = select_candidate(rows, cfg)
    metrics = []
    for mode in cfg['modes']:
        for candidate in cfg['candidates']:
            for dataset in cfg['datasets']:
                group = [rows[mode, candidate['id'], s] for s in cfg['seeds']]
                record = {'mode': mode, 'candidate': candidate['id'], 'validation_dataset': dataset}
                for metric in ('macro_f1', 'balanced_accuracy', 'accuracy'):
                    values = [r['validation'][dataset]['clean'][metric] for r in group]
                    record[metric + '_mean'] = float(np.mean(values))
                    record[metric + '_sample_sd'] = float(np.std(values, ddof=1))
                record['worst_fixed_rotation_f1_mean'] = float(np.mean([
                    min(v['macro_f1'] for v in r['validation'][dataset]['stress'].values()) for r in group]))
                record['training_seconds_mean'] = float(np.mean([r['resource']['training_seconds'] for r in group]))
                record['parameters'] = group[0]['resource']['parameters']
                record['transform_inference_us_per_window_mean'] = float(np.mean([
                    r['validation'][dataset]['batch_transform_inference_us_per_window'] for r in group]))
                metrics.append(record)
    output.mkdir(parents=True)
    with (output / 'metrics.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0])); writer.writeheader(); writer.writerows(metrics)
    write_json(output / 'summary.json', {'status': 'PASS', 'scope': cfg['scope'], 'scientific_commit': commits[0],
                                        'run_count': len(rows), 'config': cfg, 'selection': selection,
                                        'metrics': metrics, 'evidence': evidence,
                                        'holdout_status': 'HOLDOUT_NOT_OPENED'})
    print(json.dumps(selection, indent=2), flush=True)
    return selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    aggregate(args.runs, args.output)


if __name__ == '__main__':
    main()
