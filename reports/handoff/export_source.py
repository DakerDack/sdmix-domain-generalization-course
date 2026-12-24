"""Restore the reviewed course source tree without packaging any personal work."""
import hashlib
import io
from pathlib import Path
import subprocess
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REV = "7a8ac1fcecf5b7e20cc82c58532c509983ab1757"
MANIFEST = "课程源码校验.sha256"
DIGEST = "1423228d5b9af67e52c1410781b19c4bbafec73adc0effa537436e7cd7fd52e5"


def main():
    target = ROOT / "private" / "项目源码"
    manifest = (HERE / "source" / MANIFEST).read_bytes()
    if hashlib.sha256(manifest).hexdigest() != DIGEST:
        raise ValueError("Unexpected course source manifest")
    expected = {row.split("  ", 1)[1]: row[:64] for row in manifest.decode().splitlines()}
    expected[MANIFEST] = DIGEST
    if not target.exists():
        top = subprocess.check_output(["git", "rev-parse", "--show-toplevel"], cwd=ROOT)
        if Path(top.decode("utf8").strip()).resolve() != ROOT:
            raise SystemExit("Run from a Git clone of the delivery branch, not a nested copy.")
        archive = subprocess.check_output(["git", "archive", "--format=zip", REV], cwd=ROOT)
        with zipfile.ZipFile(io.BytesIO(archive)) as z:
            for name, digest in expected.items():
                extra = HERE / "source" / name
                data = extra.read_bytes() if extra.is_file() else z.read(name)
                if hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError(name)
                path = target / name
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as f:
                    f.write(data)
    actual = {p.relative_to(target).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in target.rglob("*") if p.is_file()}
    if actual != expected:
        raise ValueError("Existing source differs. Preserve it and inspect before packaging.")
    print("Verified", len(actual), "source files at", target)


if __name__ == "__main__":
    main()
