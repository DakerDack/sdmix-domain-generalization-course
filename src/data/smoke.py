"""Run one direction's full source path, normalization and minimum-batch checks."""

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np

from src.data.acquire import OUTPUT as ARCHIVES, digest, write_json
from src.data.preprocess import TRAIN, VALID
from src.data.protocol import CONFIG, DIRECTIONS, ROOT, settings
from src.data.source import load_source

OUTPUT = Path('artifacts/data_manifest/private/stage_a_pipeline')


def describe(source, label_count):
    stats = {}
    for name in (TRAIN, VALID):
        batch = source.partition(name)
        stats[name] = {'shape': list(batch.X.shape), 'n_subjects': batch.metadata.subject_id.nunique(),
                       'class_counts': np.bincount(batch.y, minlength=label_count).tolist(),
                       'subject_counts': {user: np.bincount(batch.y[batch.metadata.subject_id.eq(user).to_numpy()],
                                                           minlength=label_count).tolist()
                                          for user in sorted(batch.metadata.subject_id.unique())}}
    return stats


def cv_summary(source, classes):
    folds = []
    metadata = source.windows.metadata
    cohort = metadata.subject_id.isin(source.split.train).to_numpy()
    for split in source.loso():
        train = metadata.subject_id.isin(split.train).to_numpy()
        val = metadata.subject_id.isin(split.validation).to_numpy()
        np.testing.assert_array_equal(train ^ val, cohort)
        train_counts = np.bincount(source.windows.y[train], minlength=classes)
        val_counts = np.bincount(source.windows.y[val], minlength=classes)
        folds.append({'validation_subject': split.validation[0], 'train_subjects': list(split.train),
                      'train_class_counts': train_counts.tolist(), 'validation_class_counts': val_counts.tolist()})
    return folds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('direction', choices=DIRECTIONS)
    parser.add_argument('--source-root', type=Path)
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()
    start = perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    source = load_source(args.direction, source_root=args.source_root)
    normalizer = source.fit_normalizer()
    full_train = normalizer.apply(source.partition(TRAIN))
    np.testing.assert_allclose(full_train.X.mean(axis=(0, 2), dtype=np.float64), 0, atol=1e-6)
    np.testing.assert_allclose(full_train.X.std(axis=(0, 2), dtype=np.float64), ~normalizer.constant_axes, atol=1e-6)
    batches = {}
    for name in (TRAIN, VALID):
        batch = normalizer.apply(source.partition(name, limit=args.batch_size))
        batches[name] = {'shape': list(batch.X.shape), 'x_dtype': str(batch.X.dtype), 'y_dtype': str(batch.y.dtype),
                         'finite': bool(np.isfinite(batch.X).all()), 'fields': list(batch.metadata.columns)}
    try:
        source.partition(VALID, limit=1, dataset=source.access.target)
    except PermissionError:
        blocked = True
    else:
        raise AssertionError('Expected source API to deny target dataset')
    config = settings()
    archive = ARCHIVES / f'{source.access.source}_archive.json'
    # Only the default release path is associated with the acquisition manifest.
    # Mounted/custom source data requires a separate custodian version reference.
    archive_record = (json.loads(archive.read_text(encoding='utf-8'))['outer']
                      if args.source_root is None and archive.is_file() else None)
    classes = len(config['labels'])
    folds = cv_summary(source, classes)
    report = {'status': 'PASS', 'started_utc': started, 'elapsed_s': perf_counter() - start, 'direction': args.direction,
              'source_dataset': source.access.source, 'command': [sys.executable, '-m', 'src.data.smoke', *sys.argv[1:]],
              'python': platform.python_version(), 'head_at_run': subprocess.check_output(
                  ['git', 'rev-parse', 'HEAD'], text=True).strip(),
              'config': digest(CONFIG.relative_to(ROOT)), 'label_contract': digest(Path(config['label_contract'])),
              'source_code': [digest(Path('src/data') / f'{module}.py')
                              for module in ('protocol', 'preprocess', 'source', 'smoke')],
              'source_archive_manifest': archive_record, 'archive_hash_recomputed_by_smoke': False,
              'source_summary': describe(source, classes), 'exclusions': source.exclusions,
              'normalizer': {'type': 'population_zscore_per_axis', 'fit_subjects': list(normalizer.fit_subjects),
                             'train_windows': normalizer.n_windows, 'mean': normalizer.mean.tolist(),
                             'scale': normalizer.scale.tolist(), 'constant_axes': normalizer.constant_axes.tolist()},
              'target_request_blocked': blocked, 'batch': batches, 'loso': folds}
    write_json(OUTPUT / f'{args.direction}.json', report)
    for name, item in report['source_summary'].items():
        print(f'{name}: {item["shape"]}, {item["n_subjects"]} subjects, classes={item["class_counts"]}')
    print(f'PASS {args.direction}: train/validation batch shapes '
          f'{batches[TRAIN]["shape"]}/{batches[VALID]["shape"]}; LOSO folds={len(folds)}; target request refused')


if __name__ == '__main__':
    main()
