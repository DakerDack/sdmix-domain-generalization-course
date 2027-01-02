"""Verify frozen bytes and optionally restore known line endings in a NEW copy. No training."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
COMPAT = 'artifacts/g3_replay_v2/source_checkout_compatibility.json'
COMPAT_SHA = 'a7da679a1d7962afea3d9c7f80d428ca983735e725bb3f336ca7aadfa23584e5'
ALLOWED = {'src/performance_recovery/data.py', 'src/performance_recovery/summarize_positions.py'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(root):
    files = {}
    for line in (root / 'SOURCE.sha256').read_text(encoding='utf-8').splitlines():
        digest, name = line.split('  ', 1)
        path = (root / name).resolve()
        if name in files or not path.is_relative_to(root.resolve()) or not path.is_file() or sha(path) != digest:
            raise ValueError('Source inventory mismatch: ' + name)
        files[name] = digest
    return files


def inspect(root):
    files = inventory(root)
    if sha(root / COMPAT) != COMPAT_SHA:
        raise ValueError('Unexpected compatibility record')
    rows = json.loads((root / COMPAT).read_bytes())
    if {r['path'] for r in rows} != ALLOWED or len(rows) != 2:
        raise ValueError('Only the two documented files may be restored')
    base = root / 'experiments/g3_replay_v2'
    plan = json.loads((base / 'plan.json').read_bytes())
    if sha(base / 'plan.json') != json.loads((base / 'plan.sha256.json').read_bytes())['sha256']:
        raise ValueError('Frozen plan changed')
    restore = {}
    for row in rows:
        name = row['path']
        if row['used_by_G3_training'] is not False or plan['code_sha256'][name] != row['frozen_worktree_sha256']:
            raise ValueError('Compatibility is not bound to the frozen plan')
        if sha(root / name) == row['frozen_worktree_sha256']:
            continue
        if sha(root / name) != row['git_lf_sha256']:
            raise ValueError('Unknown source bytes: ' + name)
        data = bytearray((root / name).read_bytes())
        for pos in reversed(row['lf_byte_offsets_requiring_CR']):
            if data[pos] != 10:
                raise ValueError('Unexpected newline offset')
            data[pos:pos] = b'\r'
        if hashlib.sha256(data).hexdigest() != row['frozen_worktree_sha256']:
            raise ValueError('Restored bytes do not match the frozen fingerprint')
        restore[name] = bytes(data)
    for name, digest in {**plan['code_sha256'], **plan['input_config_sha256']}.items():
        actual = hashlib.sha256(restore[name]).hexdigest() if name in restore else sha(root / name)
        if actual != digest:
            raise ValueError('Frozen input mismatch: ' + name)
    return files, restore


def materialize(root, target):
    target = target.resolve()
    if target.exists() or target.is_relative_to(root.resolve()):
        raise FileExistsError('Choose a NEW directory outside the submitted source')
    files, restore = inspect(root)  # Validate everything before creating output.
    target.mkdir(parents=True)
    for name in files:
        dest = target / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if name in restore:
            dest.write_bytes(restore[name])
        else:
            shutil.copyfile(root / name, dest)
    record = {'scope': 'Frozen byte restoration only; no data acquisition, training or inference',
              'restored': {name: {'before': files[name], 'after': sha(target/name)} for name in restore}}
    (target / 'RESTORED_SNAPSHOT.json').write_text(json.dumps(record, indent=2)+'\n', encoding='utf-8')
    files['RESTORED_SNAPSHOT.json'] = sha(target/'RESTORED_SNAPSHOT.json')
    (target / 'SOURCE.sha256').write_text(''.join(f'{sha(target/name)}  {name}\n' for name in sorted(files)), encoding='utf-8')
    inspect(target)
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='Create a separate frozen-byte snapshot; never overwrite')
    args = parser.parse_args()
    if args.output:
        print(json.dumps(materialize(ROOT, args.output), indent=2))
    else:
        files, restore = inspect(ROOT)
        print(f'PASS: {len(files)} files checked; {len(restore)} documented newline restorations available. No files changed.')
