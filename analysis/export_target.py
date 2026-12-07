"""Stage C target export: frozen G1 windows -> NPZ contract.

Requires the approved release (`status=FROZEN`, `gate=G2_APPROVED`) and
refuses otherwise before any target read. It never fits normalization on
the target. This entry is executed only in an explicitly authorized target
evaluation, not in ordinary pull-request CI.

Run from the repository root, for example:

    python -m analysis.export_target \
        --target pamap2 \
        --release configs/experiments/stage_b_final.v2.approved.json \
        --output data/processed/final/pamap2.npz \
        --manifest artifacts/results/summary/target_manifest_pamap2.json
"""

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.data.preprocess import TRAIN, VALID, combine
from src.data.source import load_source

# The target dataset is the *source* dataset of the direction whose source is
# that dataset: uci_har_to_pamap2 loads UCI-HAR; pamap2_to_uci_har loads PAMAP2.
TARGET_DIRECTION = {
    'pamap2': 'pamap2_to_uci_har',
    'uci_har': 'uci_har_to_pamap2',
}
EXPECTED = {
    'pamap2': {'windows': 7199, 'subjects': 8},
    'uci_har': {'windows': 10299, 'subjects': 30},
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_release(path):
    release = json.loads(Path(path).read_text(encoding='utf-8'))
    if release.get('status') != 'FROZEN':
        raise ValueError('Target export requires status=FROZEN')
    if release.get('gate') != 'G2_APPROVED':
        raise PermissionError('Target export requires gate=G2_APPROVED; freeze alone is insufficient')
    return release


def git_head():
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()


def archive_record(target):
    path = Path('artifacts/data_manifest/stage_a_audit') / f'{target}_archive.json'
    if not path.exists():
        return None
    record = json.loads(path.read_text(encoding='utf-8'))
    outer = record.get('outer', {})
    return {'manifest': path.as_posix(), 'path': outer.get('path'),
            'bytes': outer.get('bytes'), 'sha256': outer.get('sha256')}


def label_names(release):
    path = Path('configs/protocol.v1.json')
    if sha256(path) != release['training_config']['label_contract_sha256']:
        raise ValueError('Label contract SHA256 does not match the frozen training config')
    return json.loads(path.read_text(encoding='utf-8'))['labels']


def validate_windows(windows, target):
    x, y, meta = windows.X, windows.y, windows.metadata
    expected = EXPECTED[target]
    if x.dtype != np.float32 or x.ndim != 3 or x.shape[1:] != (3, 64):
        raise ValueError(f'Unexpected X dtype/shape: {x.dtype} {x.shape}')
    if not np.isfinite(x).all():
        raise ValueError('Target X contains non-finite values')
    if y.dtype != np.int64 or y.shape != (len(x),) or not np.isin(y, range(6)).all():
        raise ValueError('Target y must be int64 six-class labels')
    if len(x) != expected['windows']:
        raise ValueError(f'Expected {expected["windows"]} target windows, got {len(x)}')
    subjects = sorted(set(meta.subject_id.tolist()))
    if len(subjects) != expected['subjects']:
        raise ValueError(f'Expected {expected["subjects"]} target subjects, got {len(subjects)}')
    if set(meta.dataset_id.tolist()) != {target}:
        raise ValueError('Target metadata includes a different dataset')
    if not all(str(user).startswith(target + ':') for user in subjects):
        raise ValueError('Target subject namespace is invalid')
    if not meta.subject_id.eq(meta.domain_id).all():
        raise ValueError('Target domain_id must equal namespaced subject_id')
    return subjects


def build_manifest(target, release_path, release, output, subjects, windows):
    meta = windows.metadata
    per_subject = {user: int(meta.subject_id.eq(user).sum()) for user in subjects}
    per_class = {str(i): int((windows.y == i).sum()) for i in range(6)}
    classes = label_names(release)
    config_sha = hashlib.sha256(
        json.dumps(release['training_config'], sort_keys=True).encode()
    ).hexdigest()
    return {
        'status': 'PASS',
        'scope': 'final target export; labels are for final evaluation only',
        'target_dataset': target,
        'source_direction': TARGET_DIRECTION[target],
        'gate': release.get('gate'),
        'release_file': {'path': str(release_path), 'sha256': sha256(release_path)},
        'training_config_sha256': config_sha,
        'commit': git_head(),
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'output': {'path': str(output), 'bytes': Path(output).stat().st_size,
                   'sha256': sha256(output)},
        'shape': list(windows.X.shape),
        'dtypes': {'X': str(windows.X.dtype), 'y': str(windows.y.dtype)},
        'windows': int(len(windows.X)),
        'subjects': subjects,
        'per_subject': per_subject,
        'per_class': per_class,
        'class_names': classes,
        'normalizer_fitted_on_target': False,
        'target_accessed': True,
        'source_archive': archive_record(target),
        'notes': 'Physical m/s^2, unstandardized G1 windows; checkpoint source statistics only.',
    }


def export(target, release_path, output, manifest_path):
    if target not in TARGET_DIRECTION:
        raise ValueError(f'Unknown target: {target}')
    release = read_release(release_path)  # fail before any target read
    output, manifest_path = Path(output), Path(manifest_path)
    if output.exists():
        raise FileExistsError(f'Existing target bundle preserved: {output}')
    if manifest_path.exists():
        raise FileExistsError(f'Existing manifest preserved: {manifest_path}')

    source = load_source(TARGET_DIRECTION[target])
    if source.access.source != target:
        raise PermissionError('Loaded source does not match the requested target')
    train = source.partition(TRAIN)
    valid = source.partition(VALID)
    windows = combine([train, valid], train.X.shape[2])
    subjects = validate_windows(windows, target)

    output.parent.mkdir(parents=True, exist_ok=True)
    subject_id = np.asarray(windows.metadata.subject_id.tolist(), dtype=np.str_)
    np.savez_compressed(output, X=windows.X.astype(np.float32),
                        y=windows.y.astype(np.int64),
                        subject_id=subject_id,
                        dataset_id=np.array(target))

    manifest = build_manifest(target, release_path, release, output, subjects, windows)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n',
                             encoding='utf-8')
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', required=True, choices=sorted(TARGET_DIRECTION))
    parser.add_argument('--release', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--manifest', required=True, type=Path)
    args = parser.parse_args()
    export(args.target, args.release, args.output, args.manifest)


if __name__ == '__main__':
    main()
