"""Create the separate course source folder with FS1, keeping the earlier export intact."""
import hashlib
from pathlib import Path
import shutil
import export_source

ROOT = export_source.ROOT
EXTRA = [
    'analysis/fewshot.py', 'configs/experiments/fewshot_v1.json',
    'scripts/archive_fewshot.py', 'scripts/verify_fewshot.py', 'tests/analysis/test_fewshot.py',
    'docs/course_delivery_v7/fewshot_protocol.md', 'docs/course_delivery_v7/fewshot_results.md',
    'docs/course_delivery_v7/fewshot_lock.md',
    'artifacts/fewshot_v1/SHA256SUMS.txt', 'artifacts/fewshot_v1/locked.json',
    'artifacts/fewshot_v1/pamap2.json', 'artifacts/fewshot_v1/uci_har.json',
    'artifacts/fewshot_v1/metrics.jsonl', 'artifacts/fewshot_v1/source.jsonl', 'artifacts/fewshot_v1/summary.csv'
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    export_source.main()
    base = ROOT/'private/项目源码'
    dest = ROOT/'private/项目源码-FS1'
    manifest = Path(__file__).parent/'source/FS1.sha256'
    expected = {line.split('  ',1)[1]:line[:64] for line in manifest.read_text(encoding='utf8').splitlines()}
    if sorted(expected) != sorted(EXTRA) or any(sha(ROOT/p)!=v for p,v in expected.items()):
        raise ValueError('Unexpected supplemental file or hash')
    if not dest.exists():
        shutil.copytree(base, dest)
        for name in EXTRA:
            dst = dest/name
            dst.parent.mkdir(parents=True,exist_ok=True)
            with dst.open('xb') as f:
                f.write((ROOT/name).read_bytes())
        shutil.copyfile(manifest,dest/manifest.name)
    expected.update({f.relative_to(base).as_posix():sha(f) for f in base.rglob('*') if f.is_file()})
    expected[manifest.name]=sha(manifest)
    actual = {p.relative_to(dest).as_posix():sha(p) for p in dest.rglob('*') if p.is_file()}
    if expected != actual:
        raise ValueError('Preserved existing FS1 export. Inspect local differences.')
    print('Verified',len(actual),'files at',dest)


if __name__=='__main__':
    main()
