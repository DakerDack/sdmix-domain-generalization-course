"""Run the preregistered source-only Stage A Random Forest experiment."""

import argparse
import json
import os
import pickle
import platform
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

from src.baselines.rf_audit import RF_CONFIG, RUNS, check_pipeline_revision, checked_normalizer, require, rf_config
from src.baselines.rf_features import extract_features, feature_names
from src.data.acquire import digest, write_json
from src.data.preprocess import TRAIN, VALID
from src.data.protocol import CONFIG as DATA_CONFIG, DIRECTIONS, settings
from src.data.source import load_source

METRICS = ('accuracy', 'macro_f1', 'balanced_accuracy')
PUBLIC = Path('artifacts/baselines/stage_a_rf_v1')


def score(y, predicted, names):
    cm = confusion_matrix(y, predicted, labels=np.arange(len(names)))
    tp = cm.diagonal()
    support, predicted_count = cm.sum(axis=1), cm.sum(axis=0)
    require(cm.sum() == len(y) and len(y) > 0, 'Invalid or empty evaluation labels')
    precision = np.divide(tp, predicted_count, out=np.zeros(len(names)), where=predicted_count > 0)
    recall = np.divide(tp, support, out=np.zeros(len(names)), where=support > 0)
    f1 = np.divide(2 * tp, support + predicted_count, out=np.zeros(len(names)), where=support + predicted_count > 0)
    return {'accuracy': float(tp.sum() / cm.sum()), 'macro_f1': float(f1.mean()),
            'balanced_accuracy': float(recall[support > 0].mean()), 'windows': len(y), 'confusion': cm.tolist(),
            'classes': {name: {'precision': float(precision[i]), 'recall': float(recall[i]), 'f1': float(f1[i]),
                               'support': int(support[i])} for i, name in enumerate(names)}}


def summarize(items):
    result = {}
    for metric in METRICS:
        values = [row[metric] for row in items]
        result[metric] = {'mean': float(np.mean(values)),
                          'sample_sd': float(np.std(values, ddof=1)) if len(values) > 1 else None,
                          'sample_variance': float(np.var(values, ddof=1)) if len(values) > 1 else None}
    return result


def candidate_summaries(fold_results):
    result = {}
    for candidate, folds in fold_results.items():
        # Seed-average within each held-out subject before estimating variability across subjects.
        subjects = [{key: float(np.mean([seed['metrics'][key] for seed in fold['seeds']])) for key in METRICS}
                    for fold in folds]
        result[candidate] = summarize(subjects)
    return result


def winner(summaries):
    return max(summaries, key=lambda candidate: summaries[candidate]['macro_f1']['mean'])


def validate_audit(source, config):
    path = RUNS / source.access.direction / 'audit.json'
    audit = json.loads(path.read_text(encoding='utf-8'))
    require(audit['status'] == 'PASS' and audit['direction'] == source.access.direction,
            'Matching, successful pipeline audit required before RF fit')
    for entry in (audit['rf_config'], audit['audit_source']):
        require(digest(Path(entry['path']))['sha256'] == entry['sha256'], 'Audit code or RF configuration changed')
    require(audit['pipeline_commit'] == config['pipeline_commit'], 'Pipeline revision differs from audit')
    for entry in audit['source_files']:
        raw = source.access.path(source.access.source, entry['path'])
        stat = raw.stat()
        require(stat.st_size == entry['bytes'] and stat.st_mtime_ns == entry['mtime_ns'],
                'Raw file changed since audit; rerun the audit')
    return audit


def feature_pair(source, normalizer, config, pipeline):
    # Do not fit a transform here: the caller supplies the normalizer fitted on this exact split.
    start = perf_counter()
    train = normalizer.apply(source.partition(TRAIN))
    valid = normalizer.apply(source.partition(VALID))
    options = {'hz': pipeline['sampling_rate_hz'], 'edges': config['feature_spec']['band_edges_hz']}
    x_train = extract_features(train.X, **options)
    x_valid = extract_features(valid.X, **options)
    return x_train, train.y, x_valid, valid, perf_counter() - start


def build_model(config, candidate, seed):
    return RandomForestClassifier(**config['fixed_rf'], **candidate['params'], random_state=seed)


def fit_record(model, x_train, y_train):
    start = perf_counter()
    model.fit(x_train, y_train)
    return perf_counter() - start


def normalization_record(normalizer):
    return {'subjects': list(normalizer.fit_subjects), 'windows': normalizer.n_windows,
            'mean': normalizer.mean.tolist(), 'scale': normalizer.scale.tolist()}


def evaluate_inner(source, config, pipeline, candidates):
    results = {name: [] for name in candidates}
    for ordinal, split in enumerate(source.loso(), start=1):
        inner = source.with_fold(split)
        fit = checked_normalizer(inner, outer_validation=source.split.validation)
        x_train, y_train, x_val, val, feature_s = feature_pair(inner, fit, config, pipeline)
        require(set(val.metadata.subject_id) == set(split.validation), 'Inner validation subject mismatch')
        for name, candidate in candidates.items():
            seeds = []
            for seed in config['seeds']:
                model = build_model(config, candidate, seed)
                fit_s = fit_record(model, x_train, y_train)
                metrics = score(val.y, model.predict(x_val), pipeline['labels'])
                seeds.append({'seed': seed, 'fit_s': fit_s, 'metrics': {m: metrics[m] for m in METRICS}})
            results[name].append({'validation_subject': split.validation[0], 'normalization': normalization_record(fit),
                                  'validation_windows': len(x_val), 'feature_pair_s': feature_s, 'seeds': seeds})
        print(f'Inner LOSO fold {ordinal}/{len(source.split.train)} complete', flush=True)
    return results


def evaluate_outer(source, config, pipeline, selected):
    # Outer validation features are materialized only after the inner search fixes the candidate.
    normalizer = checked_normalizer(source)
    x_train, y_train, x_val, val, feature_s = feature_pair(source, normalizer, config, pipeline)
    runs = []
    for seed in config['seeds']:
        model = build_model(config, selected, seed)
        fit_s = fit_record(model, x_train, y_train)
        prediction = model.predict(x_val)  # also warms the prediction path
        durations = []
        for _ in range(config['latency_repeats']):
            start = perf_counter()
            model.predict(x_val)
            durations.append(perf_counter() - start)
        metrics = score(val.y, prediction, pipeline['labels'])
        by_subject = {}
        for subject in source.split.validation:
            mask = val.metadata.subject_id.eq(subject).to_numpy()
            by_subject[subject] = score(val.y[mask], prediction[mask], pipeline['labels'])
        runs.append({'seed': seed, 'metrics': metrics, 'by_subject': by_subject,
                     'resources': {'fit_wall_s': fit_s, 'predict_batch_wall_s': durations,
                                   'predict_median_us_per_window': 1e6 * float(np.median(durations)) / len(x_val),
                                   'tree_count': len(model.estimators_),
                                   'total_nodes': sum(tree.tree_.node_count for tree in model.estimators_),
                                   'pickle_bytes_in_memory': len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))}})
        print(f'Outer source validation seed {seed}: macro_f1={metrics["macro_f1"]:.6f}', flush=True)
    return {'normalization': normalization_record(normalizer), 'train_feature_shape': list(x_train.shape),
            'validation_feature_shape': list(x_val.shape), 'feature_pair_s': feature_s, 'runs': runs,
            'summary': summarize([run['metrics'] for run in runs]),
            'subject_seed_average': {subject: {m: float(np.mean([run['by_subject'][subject][m] for run in runs]))
                                               for m in METRICS} for subject in source.split.validation}}


def public_summary(report):
    outer = report['outer']
    return {k: report[k] for k in ('status', 'direction', 'source_dataset', 'labels', 'selection', 'selected', 'provenance',
                                   'inner_summary', 'environment', 'runtime')} | {
        'outer': {k: outer[k] for k in ('train_feature_shape', 'validation_feature_shape', 'feature_pair_s', 'summary')}
        | {'runs': [{k: run[k] for k in ('seed', 'metrics', 'resources')} for run in outer['runs']]}}


def run(direction):
    started = datetime.now(timezone.utc)
    start = perf_counter()
    config = rf_config()
    pipeline = settings()
    check_pipeline_revision(config)
    candidates = {candidate['id']: candidate for candidate in config['candidates_in_tie_order']}
    columns = feature_names(config['feature_spec']['band_edges_hz'])
    require(len(columns) == config['feature_spec']['dimension'], 'Feature dimension differs from configuration')
    source = load_source(direction)
    audit = validate_audit(source, config)
    loaded = perf_counter()
    inner = evaluate_inner(source, config, pipeline, candidates)
    summaries = candidate_summaries(inner)
    selected = winner(summaries)
    inner_finished = perf_counter()
    print(f'Selected from inner LOSO only: {selected}', flush=True)
    outer = evaluate_outer(source, config, pipeline, candidates[selected])
    ended = perf_counter()
    return {'status': 'PASS', 'direction': direction, 'source_dataset': source.access.source, 'labels': pipeline['labels'],
            'selection': config['selection'], 'selected': candidates[selected], 'feature_columns': columns,
            'inner': inner, 'inner_summary': summaries, 'outer': outer,
            'provenance': {'data_pipeline_commit': config['pipeline_commit'],
                           'head_at_run': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                           'rf_config': digest(RF_CONFIG), 'pipeline_config': digest(DATA_CONFIG.relative_to(Path.cwd())),
                           'label_contract': digest(Path(pipeline['label_contract'])), 'source_archive': audit['source_archive'],
                           'rf_code': [digest(Path('src/baselines') / name) for name in ('rf.py', 'rf_features.py', 'rf_audit.py')],
                           'command': f'.venv/Scripts/python.exe -m src.baselines.rf {direction}'},
            'environment': {'python': platform.python_version(), 'platform': platform.platform(),
                            'logical_cpu_count': os.cpu_count(), 'rf_n_jobs': config['fixed_rf']['n_jobs'],
                            'packages': {name: version(name) for name in ('numpy', 'scipy', 'pandas', 'scikit-learn')}},
            'runtime': {'started_utc': started.isoformat(), 'source_load_wall_s': loaded - start,
                        'inner_wall_s': inner_finished - loaded, 'outer_wall_s': ended - inner_finished,
                        'total_wall_s': ended - start}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('direction', choices=DIRECTIONS)
    args = parser.parse_args()
    try:
        result = run(args.direction)
    except Exception as error:
        write_json(RUNS / args.direction / 'failure.json', {'status': 'FAILED', 'error': repr(error),
                   'direction': args.direction, 'time_utc': datetime.now(timezone.utc).isoformat()})
        raise
    write_json(RUNS / args.direction / 'results.json', result)
    write_json(PUBLIC / f'{args.direction}.json', public_summary(result))
    print(f'PASS {args.direction}; source validation only; {result["runtime"]["total_wall_s"]:.2f}s')


if __name__ == '__main__':
    main()
