"""Live GitHub metadata and local, read-only V4/V5 acceptance checks."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import urllib.request
import zipfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import check_replay_v5 as check
from src import replay_v5 as t


def get(path):
    with urllib.request.urlopen("https://api.github.com/repos/DakerDack/sdmix-domain-generalization-course/"+path,timeout=20) as r:
        return json.load(r)


def history():
    rows = {}
    for key,rev,n in [("radius_v4","2d429a9f8131d208be06f3bd36fd0d0138f3bb52",20),
                      ("replay_v5","62cc8c5aae8b8cdbe4a9707e14e45708615fd9c0",18)]:
        d = get("commits/"+rev)
        tree = subprocess.check_output(["git","rev-parse",rev+"^{tree}"],text=True).strip()
        assert d["sha"]==rev and d["commit"]["tree"]["sha"]==tree
        assert len(d["files"])==n
        items = {}
        with zipfile.ZipFile(next(Path(".tools",key).glob("*_delta.zip"))) as z:
            for f in d["files"]:
                p = f["filename"]
                data = Path(p).read_bytes()
                assert f["status"]=="added" and data==z.read(p)
                blob = subprocess.check_output(["git","show",rev+":"+p])
                assert data.replace(b"\r\n",b"\n")==blob
                assert hashlib.sha1(b"blob %d\0"%len(blob)+blob).hexdigest()==f["sha"]
                items[p] = dict(local_sha256=hashlib.sha256(data).hexdigest(),
                                git_sha256=hashlib.sha256(blob).hexdigest(),blob=f["sha"])
        rows[key] = dict(commit=rev,tree=tree,files=items)
    for pr in ("8","10"):
        d = get("pulls/"+pr)
        rows["PR"+pr] = dict(state=d["state"],merged=d["merged"],head=d["head"]["sha"])
    return rows


def local():
    check.verify()
    check.replay_buffers()
    logs = [list(map(json.loads,(t.public/f"{name}.jsonl").read_text().splitlines()))
            for name in ("training","diagnosis")]
    files = {}
    for a,b in zip(*logs,strict=True):
        job = "%d_%d"%tuple(b["job"])
        folder = t.work/"runs"/job
        assert a.pop("stdout")==(t.work/(job+".log")).read_text().splitlines()
        for name,ref in [("result",a),("trace",a["trace"]),("diagnosis",b)]:
            assert json.loads((folder/(name+".json")).read_text())==ref
        for path in [t.work/(job+".log"),*folder.glob("*.json"),folder/"best.pt",folder/"buffers.pt"]:
            assert path.stat().st_size
            files[path.as_posix()] = t.sha(path)
    assert len(files)==54
    return dict(local=files,seconds=sum(x["seconds"] for x in logs[0]),updates=sum(x["updates"] for x in logs[0]))


if __name__=="__main__":
    report = dict(**history(),**local())
    with Path("artifacts/replay_v6/history.json").open("x",newline="\r\n") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
