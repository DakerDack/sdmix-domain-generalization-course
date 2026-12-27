"""Export the final anonymous source supplement on top of the historical FS1 snapshot."""
from pathlib import Path
import shutil

import export_fs1

HERE = Path(__file__).parent
ROOT = export_fs1.ROOT
sha = export_fs1.sha


def main():
    export_fs1.main()
    base = ROOT/'private/项目源码-FS1'
    dest = ROOT/'private/项目源码-TC1'
    manifest = HERE/'source/TC1.sha256'
    names = {row[66:]:row[:64] for row in manifest.read_text(encoding='utf8').splitlines()}
    additions = {}
    for name, digest in names.items():
        path = HERE/'source'/name if name == '00-复现入口.txt' else ROOT/name
        if (base/name).exists() or not (dest/name).resolve().is_relative_to(dest.resolve()):
            raise ValueError(name)
        if sha(path) != digest:
            raise ValueError('Unexpected hash: '+name)
        additions[name] = path
    additions[manifest.name] = manifest
    if not dest.exists():
        shutil.copytree(base,dest)
        for name,path in additions.items():
            target = dest/name
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('xb') as f:
                f.write(path.read_bytes())
    expected = {p.relative_to(base).as_posix():sha(p) for p in base.rglob('*') if p.is_file()}
    expected.update({n:sha(p) for n,p in additions.items()})
    actual = {p.relative_to(dest).as_posix():sha(p) for p in dest.rglob('*') if p.is_file()}
    if actual != expected:
        raise ValueError('Existing source export differs. Preserve the files and inspect locally.')
    print('Verified',len(expected),'TC1 source files including three manifests')


if __name__ == '__main__':
    main()
