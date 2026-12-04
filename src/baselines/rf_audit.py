"""Check the frozen Stage A source paths against raw metadata before RF fitting."""

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.data.acquire import OUTPUT as ARCHIVES, digest, write_json
from src.data.preprocess import TRAIN, VALID
from src.data.protocol import CONFIG as DATA_CONFIG, DIRECTIONS, settings
from src.data.source import load_source

RF_CONFIG = Path('configs/data/stage_a_rf.v1.json')
RUNS = Path('artifacts/baselines/runs/stage_a_rf_v1')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rf_config():
    return json.loads(RF_CONFIG.read_text(encoding='utf-8'))


def check_pipeline_revision(config):
    subprocess.run(['git', 'diff', '--exit-code', config['pipeline_commit'], '--',
                    'src/data', DATA_CONFIG.relative_to(Path.cwd()).as_posix(), 'configs/protocol.v1.json',
                    'tests/data/test_source_pipeline.py'], check=True)


def checked_normalizer(source, *, outer_validation=()):
    """Independently derive allowed fit rows from subject membership and verify the moment values."""
    train, valid = set(source.split.train), set(source.split.validation)
    require(not train & valid and not train & set(outer_validation), 'Normalization fit overlaps a held-out group')
    owner = source.windows.metadata.subject_id
    expected = source.windows.X[owner.isin(train).to_numpy()]
    seen_train = source.partition(TRAIN)
    seen_valid = source.partition(VALID)
    require(set(seen_train.metadata.subject_id) == train and set(seen_valid.metadata.subject_id) == valid,
            'Source partition contains an unexpected subject')
    fit = source.fit_normalizer()
    require(set(fit.fit_subjects) == train and fit.n_windows == len(expected), 'Unexpected normalization fit rows')
    np.testing.assert_allclose(fit.mean, expected.mean(axis=(0, 2), dtype=np.float64), atol=1e-12, rtol=1e-12)
    scale = expected.std(axis=(0, 2), dtype=np.float64)
    np.testing.assert_allclose(fit.scale, np.where(scale == 0, 1, scale), atol=1e-12, rtol=1e-12)
    return fit


def check_uci(source, config):
    metadata = source.windows.metadata
    mapping = config['label_mapping']['uci_har']
    files = []
    for publication, split in [('train', TRAIN), ('test', VALID)]:
        access = source.access
        label_file = access.path('uci_har', f'{publication}/y_{publication}.txt')
        user_file = access.path('uci_har', f'{publication}/subject_{publication}.txt')
        raw_label = np.loadtxt(label_file, dtype=np.int64, ndmin=1)
        raw_owner = np.loadtxt(user_file, dtype=np.int64, ndmin=1)
        rows = metadata.loc[metadata.split.eq(split)]
        np.testing.assert_array_equal(rows.raw_start, np.arange(len(raw_label)))
        np.testing.assert_array_equal(rows.subject_id, [f'uci_har:{uid}' for uid in raw_owner])
        np.testing.assert_array_equal(source.windows.y[rows.index], [mapping[int(raw)] for raw in raw_label])
        require(rows.source_partition.eq(publication).all() and rows.record_id.eq('unknown').all(),
                'UCI release partition or record semantics changed')
        files += [label_file, user_file, *(access.path('uci_har', f'{publication}/Inertial Signals/total_acc_{a}_{publication}.txt')
                                           for a in 'xyz')]
    return files, {'published_window_links_checked': len(metadata)}


def check_pam(source, config):
    metadata = source.windows.metadata
    params = config['pamap2']
    mapping = config['label_mapping']['pamap2']
    factor = params['input_rate_hz'] // config['sampling_rate_hz']
    width = factor * config['window_samples']
    stride = factor * params['stride_samples']
    files = []
    checked = 0
    for item in sorted(source.access.path('pamap2', 'Protocol').glob('subject*.dat')):
        record = f'Protocol/{item.name}'
        path = source.access.path('pamap2', record)
        files.append(path)
        # Read the fields independently of the preprocessing path.
        data = pd.read_csv(path, sep=r'\s+', header=None, usecols=[0, 1, 21, 22, 23], dtype=np.float64).to_numpy()
        rows = metadata.loc[metadata.record_id.eq(record)]
        require(rows.subject_id.eq(f'pamap2:{int(item.stem[7:])}').all(), 'PAMAP2 record subject mismatch')
        for (start, stop), segment in rows.groupby(['filter_start', 'filter_stop']):
            raw = data[start:stop]
            require(0 <= start < stop <= len(data) and np.isfinite(raw).all(), 'Invalid PAMAP2 filter slice')
            raw_label = int(raw[0, 1])
            dt = np.diff(raw[:, 0])
            require(raw_label in mapping and np.all(raw[:, 1] == raw_label) and
                    np.all((dt >= params['timestamp_step_min_s']) & (dt <= params['timestamp_step_max_s'])),
                    'PAMAP2 filtering crosses a label or timestamp break')
            np.testing.assert_array_equal(segment.raw_start, np.arange(start, stop - width + 1, stride))
            np.testing.assert_array_equal(segment.raw_stop, segment.raw_start + width)
            np.testing.assert_array_equal(source.windows.y[segment.index], np.full(len(segment), mapping[raw_label]))
            checked += len(segment)
    require(checked == len(metadata), 'Not all PAMAP2 window origins were checked')
    return files, {'window_origins_checked': checked, 'nominal_overlap_raw_rows': width - stride}


def run_audit(direction):
    start = perf_counter()
    config = rf_config()
    check_pipeline_revision(config)
    pipeline = settings()
    source = load_source(direction)
    dataset = source.access.source
    count = config['expected_source_subjects'][dataset]
    require([len(source.split.train), len(source.split.validation)] == count, 'Unexpected outer subject counts')
    try:
        source.partition(VALID, limit=1, dataset=source.access.target)
    except PermissionError:
        pass
    else:
        raise ValueError('Source accessor served a target request')
    for partition in (TRAIN, VALID):
        require(set(source.partition(partition).y) == set(range(len(pipeline['labels']))), 'Missing outer classes')
    checked_normalizer(source)
    folds = list(source.loso())
    require({fold.validation[0] for fold in folds} == set(source.split.train) and len(folds) == count[0],
            'LOSO does not cover exactly the outer training subjects')
    for fold in folds:
        inner = source.with_fold(fold)
        fit = checked_normalizer(inner, outer_validation=source.split.validation)
        fit.apply(inner.partition(VALID, limit=1))
    files, checks = (check_uci if dataset == 'uci_har' else check_pam)(source, pipeline)
    manifest = json.loads((ARCHIVES / f'{dataset}_archive.json').read_text(encoding='utf-8'))['outer']
    archive = digest(Path(manifest['path']))
    require(archive['bytes'] == manifest['bytes'] and archive['sha256'] == manifest['sha256'], 'Source ZIP changed')
    file_records = [{**digest(path), 'path': path.relative_to(source.access.root).as_posix(),
                     'mtime_ns': path.stat().st_mtime_ns} for path in files]
    return {'status': 'PASS', 'direction': direction, 'pipeline_commit': config['pipeline_commit'],
            'source_archive': archive, 'source_files': file_records,
            'rf_config': digest(RF_CONFIG), 'audit_source': digest(Path('src/baselines/rf_audit.py')),
            'outer_subject_counts': count, 'normalizer_folds_checked': len(folds),
            'normalized_outer_training_groups_checked': 1, 'target_request_blocked': True,
            'elapsed_s': perf_counter() - start, 'completed_utc': datetime.now(timezone.utc).isoformat(), **checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('direction', choices=DIRECTIONS)
    args = parser.parse_args()
    output = RUNS / args.direction / 'audit.json'
    try:
        result = run_audit(args.direction)
    except Exception as error:
        write_json(output, {'status': 'FAILED', 'direction': args.direction, 'error': repr(error)})
        raise
    write_json(output, result)
    print(f"PASS {args.direction}: {result['normalizer_folds_checked']} inner folds, "
          f"{len(result['source_files'])} raw source files hashed, target access refused; {result['elapsed_s']:.2f}s")


if __name__ == '__main__':
    main()
