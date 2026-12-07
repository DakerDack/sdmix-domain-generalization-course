"""Evaluate the frozen Stage A Random Forest on the exported target NPZ.

This fills the gap that `src.training.predict` only supports CNN checkpoints.
The RF candidate is the Stage A frozen selection; no target-based selection,
tuning, or normalization is performed. It is executed only in an explicitly
authorized target evaluation, not in ordinary pull-request CI.

Run from the repository root after G2_APPROVED:

    python -m analysis.evaluate_rf_targets \
        --targets data/processed/final \
        --release configs/experiments/stage_b_final.v2.approved.json \
        --output artifacts/results/raw
"""

import argparse
import hashlib
import json
import pickle
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np

from src.baselines.rf import build_model, feature_pair, score
from src.baselines.rf_audit import checked_normalizer, rf_config
from src.baselines.rf_features import extract_features
from src.data.acquire import digest, write_json
from src.data.protocol import DIRECTIONS, settings
from src.data.source import load_source
from src.training.run import validate_config

PUBLIC_RF = Path('artifacts/baselines/stage_a_rf_v1')
TARGET_FOR_DIRECTION = {
    'uci_har_to_pamap2': 'pamap2',
    'pamap2_to_uci_har': 'uci_har',
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_release(path):
    release = json.loads(Path(path).read_text(encoding='utf-8'))
    if release.get('status') != 'FROZEN':
        raise ValueError('Target evaluation requires status=FROZEN')
    if release.get('gate') != 'G2_APPROVED':
        raise PermissionError('Target evaluation requires gate=G2_APPROVED')
    return release


def load_target(path, target):
    with np.load(path, allow_pickle=False) as bundle:
        x, y, subjects = bundle['X'], bundle['y'], bundle['subject_id']
        dataset = str(bundle['dataset_id'].item())
    if dataset != target:
        raise ValueError(f'Target dataset mismatch: {dataset} != {target}')
    if x.dtype != np.float32 or x.ndim != 3 or x.shape[1:] != (3, 64):
        raise ValueError(f'Unexpected target X dtype/shape: {x.dtype} {x.shape}')
    if not np.isfinite(x).all():
        raise ValueError('Target X contains non-finite values')
    if y.dtype != np.int64 or y.shape != (len(x),) or not np.isin(y, range(6)).all():
        raise ValueError('Target y must be int64 six-class labels')
    if subjects.shape != y.shape or not all(str(user).startswith(target + ':') for user in subjects):
        raise ValueError('Target subject namespace is invalid')
    return x, y, np.asarray(subjects, dtype=str), dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--targets', required=True, type=Path)
    parser.add_argument('--release', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seeds', default='7,17,27')
    args = parser.parse_args()

    release = read_release(args.release)
    validate_config(release['training_config'])
    for item in release.get('code', []):
        if digest(Path(item['path']))['sha256'] != item['sha256']:
            raise ValueError(f'Implementation differs from the G2 frozen release: {item["path"]}')
    seeds = [int(value) for value in args.seeds.split(',')]
    config = rf_config()
    pipeline = settings()
    labels = pipeline['labels']

    for direction, target in TARGET_FOR_DIRECTION.items():
        if DIRECTIONS[direction][1] != target:
            raise ValueError(f'Direction/target mismatch: {direction}')
        selection = json.loads((PUBLIC_RF / f'{direction}.json').read_text(encoding='utf-8'))
        selected = selection['selected']
        source = load_source(direction)
        normalizer = checked_normalizer(source)
        x_train, y_train, _, _, _ = feature_pair(source, normalizer, config, pipeline)

        target_path = args.targets / f'{target}.npz'
        x_target, y_target, subjects, _ = load_target(target_path, target)
        standardized = ((x_target - normalizer.mean[None, :, None]) /
                        normalizer.scale[None, :, None]).astype(np.float32)
        if not np.isfinite(standardized).all():
            raise ValueError('Source normalization produced non-finite target values')
        edges = config['feature_spec']['band_edges_hz']
        x_target_features = extract_features(standardized,
                                             hz=pipeline['sampling_rate_hz'], edges=edges)

        for seed in seeds:
            output = args.output / 'rf' / direction / 'random_forest' / f'{seed}.json'
            if output.exists():
                raise FileExistsError(f'Existing target result preserved: {output}')
            model = build_model(config, selected, seed)
            start = perf_counter()
            model.fit(x_train, y_train)
            fit_s = perf_counter() - start
            start = perf_counter()
            prediction = model.predict(x_target_features)
            predict_s = perf_counter() - start
            overall = score(y_target, prediction, labels)
            by_subject = {}
            for user in sorted(set(subjects.tolist())):
                mask = subjects == user
                by_subject[user] = score(y_target[mask], prediction[mask], labels)
            result = {
                'status': 'PASS',
                'scope': 'final target evaluation; frozen Stage A RF; no target selection or tuning',
                'direction': direction,
                'method': 'random_forest',
                'seed': seed,
                'selected_candidate': selected,
                'release': {'path': str(args.release), 'sha256': sha256(args.release)},
                'target_dataset': target,
                'target_bundle': digest(target_path),
                'target_access_after_g2': release.get('gate') == 'G2_APPROVED',
                'normalization': {'fit_subjects': list(normalizer.fit_subjects),
                                  'train_windows': normalizer.n_windows,
                                  'mean': normalizer.mean.tolist(),
                                  'scale': normalizer.scale.tolist(),
                                  'fitted_on_target': False},
                'source_summary': {'train_shape': list(x_train.shape),
                                   'target_shape': list(x_target_features.shape),
                                   'n_subjects': len(by_subject)},
                'overall': overall,
                'subjects': by_subject,
                'resource': {'fit_seconds': fit_s,
                             'predict_seconds': predict_s,
                             'predict_us_per_window': 1e6 * predict_s / len(y_target),
                             'tree_count': len(model.estimators_),
                             'total_nodes': sum(tree.tree_.node_count for tree in model.estimators_),
                             'pickle_bytes_in_memory': len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))},
                'created_utc': datetime.now(timezone.utc).isoformat(),
            }
            write_json(output, result)
            print(f'{direction} random_forest seed={seed} '
                  f'macro_f1={overall["macro_f1"]:.6f}', flush=True)


if __name__ == '__main__':
    main()
