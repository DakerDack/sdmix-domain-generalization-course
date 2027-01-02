"""Export an exact committed source snapshot; never package personal or ignored files."""
import hashlib
import io
from pathlib import Path
import subprocess
import zipfile

ROOT=Path(__file__).resolve().parents[2]
def digest(data):return hashlib.sha256(data).hexdigest()
def main():
    revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    target=ROOT/'private'/('项目源码-G3ReplayV2-'+revision[:8])
    data=subprocess.check_output(['git','archive','--format=zip',revision],cwd=ROOT)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        expected={}
        for entry in archive.infolist():
            if entry.is_dir():continue
            path=(target/entry.filename).resolve()
            if not path.is_relative_to(target.resolve()):raise ValueError('Archive path escapes destination')
            value=archive.read(entry)
            expected[entry.filename]=value
        expected['SOURCE_COMMIT.txt']=(revision+'\n').encode()
        expected['SOURCE.sha256']=''.join(f'{digest(value)}  {name}\n' for name,value in sorted(expected.items())).encode('utf-8')
        if not target.exists():
            for name,value in expected.items():
                path=target/name;path.parent.mkdir(parents=True,exist_ok=True)
                with path.open('xb') as stream:stream.write(value)
        actual={p.relative_to(target).as_posix():digest(p.read_bytes()) for p in target.rglob('*') if p.is_file()}
        if actual!={name:digest(value) for name,value in expected.items()}:
            raise ValueError('Existing snapshot differs; preserved without overwriting')
    print('Verified exact source commit',revision,'files',len(expected),'path',target)
    return target
if __name__=='__main__':main()
