"""Versioned five-class views of the two previously observed development sources."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from src.data.acquire import digest, write_json
from src.data.preprocess import TRAIN, VALID
from src.data.protocol import settings
from src.data.source import load_source

CONFIG = Path('configs/performance_v2/development.v1.json')
DIRECTIONS = {'uci_har': 'uci_har_to_pamap2', 'pamap2': 'pamap2_to_uci_har'}


def config():
    cfg = json.loads(CONFIG.read_text(encoding='utf-8'))
    if (digest(Path(cfg['g1_data_config']))['sha256'] != cfg['g1_data_config_sha256'] or
            digest(Path('configs/protocol.v1.json'))['sha256'] != cfg['g1_label_contract_sha256']):
        raise ValueError('G1 frozen data fingerprint mismatch')
    old = settings()
    if old['labels'][:5] != cfg['labels']:
        raise ValueError('Five-class semantics differ from declared mapping')
    for dataset in DIRECTIONS:
        mapping = {str(k): v for k, v in old['label_mapping'][dataset].items() if v < 5}
        if mapping != cfg['raw_mapping'][dataset]:
            raise ValueError('Five-class mapping mismatch')
    return cfg


def five_class(windows):
    if not np.isin(windows.y, range(6)).all():
        raise ValueError('Unknown input class; expected immutable six-class G1 view')
    return windows.take(np.flatnonzero(windows.y < 5))


def validate_development(w):
    x, y, m = w.X, w.y, w.metadata
    if (x.shape != (len(y), 3, 64) or x.dtype != np.float32 or not np.isfinite(x).all()
            or y.dtype != np.int64 or not len(y) or not np.isin(y, range(5)).all()):
        raise ValueError('Invalid five-class development windows')
    if (not set(m.dataset_id) <= DIRECTIONS.keys() or set(m.split) != {TRAIN, VALID}
            or not m.subject_id.eq(m.domain_id).all()):
        raise PermissionError('Only namespaced source training/validation data are allowed')
    if not all(u.startswith(d + ':') for u, d in zip(m.subject_id, m.dataset_id)):
        raise ValueError('Invalid subject namespace')
    if (m.groupby('subject_id').split.nunique() > 1).any():
        raise ValueError('A subject crosses training/validation')
    known = m.loc[~m.record_id.eq('unknown')]
    if (known.groupby(['dataset_id', 'record_id']).split.nunique() > 1).any():
        raise ValueError('A record crosses training/validation')
    if m.duplicated(['dataset_id', 'source_file', 'raw_start', 'raw_stop']).any():
        raise ValueError('Repeated raw window locator')
    owners = {}
    for a, user in zip(x, m.subject_id):
        key = hashlib.sha256(a.tobytes()).hexdigest()
        if owners.setdefault(key, user) != user:
            raise ValueError('Exact signal duplicate across subjects')


def describe(w):
    result = {}
    for role in (TRAIN, VALID):
        ids = np.flatnonzero(w.metadata.split.eq(role).to_numpy())
        x, y, m = w.X[ids], w.y[ids], w.metadata.iloc[ids]
        result[role] = {
            'windows': len(ids), 'shape': list(x.shape), 'class_counts': np.bincount(y, minlength=5).tolist(),
            'subjects': sorted(m.subject_id.unique().tolist()),
            'by_subject': {u: np.bincount(y[m.subject_id.eq(u).to_numpy()], minlength=5).tolist()
                           for u in sorted(m.subject_id.unique())},
            'known_records': sorted(set(m.record_id) - {'unknown'}),
            'unknown_record_windows': int(m.record_id.eq('unknown').sum()),
            'physical_X_sha256': hashlib.sha256(x.tobytes()).hexdigest(),
            'y_sha256': hashlib.sha256(y.tobytes()).hexdigest(),
            'metadata_sha256': hashlib.sha256(m.to_json(orient='records').encode()).hexdigest()}
    return result


def load_development(dataset, *, source_root=None):
    if dataset not in DIRECTIONS:  # deny USC before config, archive or data I/O
        raise PermissionError('Independent holdout is unavailable to development')
    cfg = config()
    archive = None
    if source_root is None:
        archive = digest(Path(f'data/raw/{dataset}/{dataset}_{240 if dataset == "uci_har" else 231}.zip'))
        reference = json.loads(Path(f'artifacts/data_manifest/stage_a_audit/{dataset}_archive.json').read_text())
        if archive['sha256'] != reference['outer']['sha256']:
            raise ValueError('Source archive differs from frozen G1 release')
    source = load_source(DIRECTIONS[dataset], source_root=source_root)
    w = five_class(source.windows)
    validate_development(w)
    return w, {'version': cfg['version'], 'dataset': dataset, 'source_archive': archive,
               'excluded_lying_windows': int((source.windows.y == 5).sum()),
               'g1_exclusions': source.exclusions, 'partitions': describe(w),
               'independent_holdout_accessed': False, 'custom_fixture': source_root is not None}


def fit_normalizer(x, metadata, kind):
    if (not len(x) or not metadata.split.eq(TRAIN).all() or
            not set(metadata.dataset_id) <= DIRECTIONS.keys()):
        raise PermissionError('Fit normalization on source training only')
    if kind == 'axis_zscore':
        mean = x.mean((0, 2), dtype=np.float64)
        scale = x.std((0, 2), dtype=np.float64)
    elif kind == 'isotropic_rms':
        mean = np.zeros(x.shape[1])
        scale = np.full(x.shape[1], np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    else:
        raise ValueError('Unknown source normalizer')
    return {'kind': kind, 'mean': mean.tolist(), 'scale': np.where(scale > 1e-12, scale, 1.).tolist(),
            'fit_subjects': sorted(metadata.subject_id.unique().tolist()), 'train_windows': len(x)}


def apply_normalizer(x, normalizer):
    return ((x - np.asarray(normalizer['mean'])[None, :, None]) /
            np.asarray(normalizer['scale'])[None, :, None]).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Existing P0 evidence preserved')
    reports = {d: load_development(d)[1] for d in DIRECTIONS}
    write_json(args.output, {'status': 'PASS', 'config': digest(CONFIG), 'sources': reports,
                            'holdout_status': 'HOLDOUT_NOT_OPENED'})
    for name, row in reports.items():
        print(name, {k: v['class_counts'] for k, v in row['partitions'].items()}, flush=True)


if __name__ == '__main__':
    main()
