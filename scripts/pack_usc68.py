"""Build and independently re-open a private Linux offline archive."""
from pathlib import Path
import hashlib
import json
import platform
import subprocess
import sys
import time
import zipfile

base = Path(".tools/cloud_course")
out = base/"upload/SDMix_USC68.zip"
temp = Path(".tools/usc68")/str(time.time_ns())
temp.mkdir()
plan = json.loads(Path("artifacts/usc68/plan.json").read_bytes())
runtime = base/"runtime"
template = json.loads((base/"check_upload/SDMixCloud/scan/bundle.json").read_bytes())
files = {}


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def add(p,expected=None,key=None):
    p = Path(p)
    k = key or p.as_posix()
    assert k not in files and (not expected or sha(p)==expected),p
    files[k] = p


for k,h in template["hashes"].items():
    if k.startswith(".tools/recovery/official_cpu/") or k in (
            "original/robustlearn/LICENSE","configs/paper_v1.json","src/paper_v1.py"):
        add(k,h)
assert len(files)==6
for k in ["src/usc68.py","scripts/cloud_usc68.py","configs/course_gile.json",
          "artifacts/usc68/plan.json","scripts/test_usc68.py"]:
    add(k)
add("configs/usc68.json",plan["config"])
add(".tools/final9/gile2.zip",json.loads(Path("configs/course_gile.json").read_bytes())["archive"])
add("scripts/usc68.sh",key="run.sh")
add("docs/course_fill/usc68.md",key="README.md")
for k,info in plan["files"].items():
    add(Path(".tools/usc68/cache")/k,info["sha256"])
for name,url,h in json.loads((runtime/"sources.json").read_bytes()):
    add(runtime/name,h,"runtime/"+name)
add(runtime/"sources.json",key="runtime/sources.json")
assert len([k for k in files if k.endswith(".npz")])==16
assert not any(k.endswith((".pt",".pem",".env",".mat")) for k in files)
sums = "".join(f"{sha(p)}  {k}\n" for k,p in files.items())
with zipfile.ZipFile(temp/out.name,"x") as z:
    for k,p in files.items():
        method = zipfile.ZIP_STORED if k.startswith("runtime/") else zipfile.ZIP_DEFLATED
        z.write(p,"SDMixUSC68/"+k,compress_type=method,compresslevel=1)
    z.writestr("SDMixUSC68/SHA256SUMS",sums)
folder = temp/"SDMixUSC68"
with zipfile.ZipFile(temp/out.name) as z:
    assert len(z.namelist())==len(files)+1 and z.testzip() is None
    z.extractall(temp)
assert (folder/"SHA256SUMS").read_bytes()==sums.encode()
for line in sums.splitlines():
    h,k = line.split("  ")
    assert h==sha(folder/k)
assert b"\r" not in (folder/"run.sh").read_bytes()
for action in ["check","export"]:
    subprocess.run([sys.executable,"-B","scripts/cloud_usc68.py",action],cwd=folder,check=True)
with zipfile.ZipFile(next(folder.glob("return_usc68_0_*.zip"))) as z:
    assert z.testzip() is None and len(z.namelist())==3
if out.exists():
    raise FileExistsError(out)
(temp/out.name).rename(out)
out.with_suffix(".sha256").write_bytes((sha(out)+"  "+out.name+"\n").encode())
print(out,out.stat().st_size,sha(out),len(files)+1,folder,sha(folder/"SHA256SUMS"))
