"""Composition checks for Stage C target manifests (no data loading)."""

import argparse
import json
from pathlib import Path

EXPECTED = {
    'pamap2': {'windows': 7199, 'subjects': 8},
    'uci_har': {'windows': 10299, 'subjects': 30},
}


def verify_manifest(new, committed, target):
    expected = EXPECTED[target]
    if new.get('windows') != expected['windows']:
        raise ValueError(f'{target}: expected {expected["windows"]} windows, got {new.get("windows")}')
    if len(new.get('subjects', [])) != expected['subjects']:
        raise ValueError(f'{target}: expected {expected["subjects"]} subjects, got {len(new.get("subjects", []))}')
    if new.get('normalizer_fitted_on_target') is not False:
        raise ValueError(f'{target}: target normalization must not be fitted')
    if new.get('windows') != committed.get('windows'):
        raise ValueError(f'{target}: window count differs from committed manifest')
    if new.get('subjects') != committed.get('subjects'):
        raise ValueError(f'{target}: subject list differs from committed manifest')
    if new.get('per_class') != committed.get('per_class'):
        raise ValueError(f'{target}: per-class counts differ from committed manifest')
    return {
        'status': 'PASS',
        'target': target,
        'windows': new['windows'],
        'subjects': len(new['subjects']),
        'per_class': new['per_class'],
        'npz_sha256': new.get('output', {}).get('sha256'),
        'committed_npz_sha256': committed.get('output', {}).get('sha256'),
        'note': 'Container SHA is recorded for evidence; zip metadata can change between exports.',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', required=True, choices=sorted(EXPECTED))
    parser.add_argument('--new', required=True, type=Path)
    parser.add_argument('--committed', required=True, type=Path)
    args = parser.parse_args()
    result = verify_manifest(json.loads(args.new.read_text(encoding='utf-8')),
                             json.loads(args.committed.read_text(encoding='utf-8')),
                             args.target)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
