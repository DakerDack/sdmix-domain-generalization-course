"""Local, fail-closed scoring for the private 204-job return archive."""
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

sys.path.insert(0,str(Path.cwd()))
import numpy as np
import torch
from src import usc68 as u
from scripts import cloud_usc68 as runner

base = Path("artifacts/usc68")
manifest = base/"cloud.sha256"


def digest(b):
    return hashlib.sha256(b).hexdigest()


def validate(z):
    sig = runner.sha(manifest)
    if z.read("SHA256SUMS")!=manifest.read_bytes() or len(set(z.namelist()))!=len(z.namelist()):
        raise ValueError("Invalid manifest or duplicate entries")
    for line in manifest.read_text().splitlines():
        h,k = line.split("  ")
        if k.startswith(("configs/","src/",".tools/","artifacts/","scripts/")) and runner.sha(Path(k))!=h:
            raise ValueError("Changed input "+k)
    plan = json.loads(runner.plan_path.read_bytes())
    jobs = plan["jobs"]
    assert len(jobs)==204
    required = {f"results/{j['id']}/{name}" for j in jobs for name in ("train.json","best.pt","progress.jsonl")}
    if not required.issubset(z.namelist()):
        raise ValueError("Incomplete return, no scoring")
    env = json.loads(z.read("results/environment.json"))
    if env["signature"]!=sig or env["arch"]!="x86_64" or env["torch"]!="2.8.0+cpu":
        raise ValueError("Unexpected training environment")
    for j in jobs:
        prefix = f"results/{j['id']}/"
        row = json.loads(z.read(prefix+"train.json"))
        trace = row["trace"]
        n = j["updates"]
        step = n//100 if j["method"]=="GILE" else 100
        if (row["job"]!=j or row["signature"]!=sig or
            [a[0] for a in trace]!=list(range(step,n,step))+[n] or
            any(len(a[3])!=3 or not np.isfinite(a[2]).all() or not np.isfinite(a[1]) or
                not all(0<=x<=1 for x in a[3]) or abs(np.mean(a[3])-a[1])>1e-12 for a in trace) or
            max(trace,key=lambda a:a[1])[0]!=row["chosen"] or
            row["sha256"]!=digest(z.read(prefix+"best.pt"))):
            raise ValueError("Training audit failed "+j["id"])
    return jobs


def score(j,ck):
    gile = j["method"]=="GILE"
    classes = 12 if j["table"]==4 else 6
    net = u.model()[0] if gile else u.network(200 if classes==12 else 50,classes)
    net.load_state_dict(ck["weights"])
    key = f"t{j['table']}-{j['hold']}"
    truth,pred,people = [],[],[]
    for k in (0,1):
        a,b = u.load(key,k)
        x = ((a-ck["mu"])/ck["sigma"]).contiguous()
        if gile:
            x = x.view(len(x),200,6)
        pred.extend(u.predict(net,x,gile).tolist())
        truth.extend(b.tolist())
        with np.load(u.cache/f"{key}-{k}.npz",allow_pickle=False) as f:
            people.extend(f["user"].tolist())
    idx = np.array(truth)*classes+np.array(pred)
    def counts(values):
        return np.bincount(values,minlength=classes**2).reshape(classes,classes)
    cm = counts(idx)
    return dict(job=j,chosen=ck["chosen"],confusion=cm.tolist(),
                per_user={str(i):counts(idx[np.array(people)==i]).tolist() for i in sorted(set(people))},
                **u.v1.metric(cm))


def main(path):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with zipfile.ZipFile(path) as z:
        jobs = validate(z)
        lock = base/"locked.json"
        binding = dict(archive=runner.sha(path),manifest=runner.sha(manifest),
                       scorer=runner.sha(Path(__file__)),torch=str(torch.__version__),jobs=len(jobs))
        if not lock.exists():
            with lock.open("x") as f:
                json.dump(binding,f)
        if json.loads(lock.read_bytes())!=binding:
            raise ValueError("Different archive or code after lock")
        folder = base/"scores"
        folder.mkdir(exist_ok=True)
        for j in jobs:
            p = folder/(j["id"]+".json")
            if p.exists():
                if json.loads(p.read_bytes())["job"]!=j:
                    raise ValueError("Unexpected score")
                continue
            prefix = "results/"+j["id"]+"/"
            ck = torch.load(io.BytesIO(z.read(prefix+"best.pt")),map_location="cpu",weights_only=True)
            if ck["chosen"]!=json.loads(z.read(prefix+"train.json"))["chosen"]:
                raise ValueError("Wrong checkpoint")
            row = score(j,ck)
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(row,allow_nan=False))
            tmp.rename(p)
        print("Scored",len(jobs))


if __name__=="__main__":
    main(Path(sys.argv[1]))
