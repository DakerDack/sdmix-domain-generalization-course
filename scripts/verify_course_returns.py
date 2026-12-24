"""Validate the three private DSADS cloud returns against the frozen queue."""
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import zipfile

sys.path.insert(0,str(Path.cwd()))
import numpy as np
import torch
from src import course_fill as c
from scripts.course_position_local import partition

cloud = Path(".tools/cloud_course")
inbox = cloud/"inbox"
allocation = c.out/"position_allocation.json"


def require(ok,detail):
    if not ok:
        raise ValueError(detail)


def preserve(path,data):
    if path.exists():
        require(path.read_bytes()==data,path)
    else:
        with path.open("xb") as f:
            f.write(data)


@torch.no_grad()
def replay(job,row,path,cache):
    # Only source splits, never the final scoring inputs.
    key = (job["hold"],job["params"].get("segments"),job["seed"] if job["mode"]=="iid" else None)
    if key not in cache:
        parts = [d for d in c.sources(job) if d[0] is not None]
        mu,sd = c.v.stats([torch.from_numpy(d[0][0])[:,:,None] for d in parts])
        valid = [(torch.from_numpy(d[1][0])[:,:,None].contiguous(),d[1][1]) for d in parts]
        cache[key] = mu,sd,valid
    mu,sd,valid = cache[key]
    ck = torch.load(path,weights_only=True,map_location="cpu")
    require(ck["step"]==row["chosen"],job["id"])
    torch.testing.assert_close(ck["mu"],mu,rtol=1e-5,atol=1e-6)
    torch.testing.assert_close(ck["sigma"],sd,rtol=1e-5,atol=1e-6)
    net = c.v1.network(valid[0][0],19)
    net.load_state_dict(ck["weights"],strict=True)
    net.eval()
    require(all(torch.isfinite(x).all() for x in net.state_dict().values()),job["id"])
    count = sum(p.numel() for p in net.parameters())
    if job["method"]=="DANN":
        count += 257*len(valid)
    require(row["parameters"]==count,job["id"])
    acc = []
    for x,y in valid:
        logits = torch.cat([net((a-ck["mu"])/ck["sigma"]) for a in x.split(256)])
        require(torch.isfinite(logits).all(),job["id"])
        acc.append(float(np.mean(logits.argmax(1).numpy()==y)))
    expected = max(r[2] for r in row["trace"])
    delta = float(np.mean(acc))-expected
    require(abs(delta)<1e-10,(job["id"],expected,acc,delta))
    return dict(id=job["id"],sha256=row["sha256"],chosen=row["chosen"],source_acc=acc,delta=delta)


def check(mode):
    local = partition() if mode=="position" else []
    jobs = [j for j in c.jobs(mode) if j not in local]
    n = len(jobs)
    archive, = inbox.glob(f"return_{mode}_{n}_*.zip")
    log = inbox/(mode+".log")
    lines = log.read_text().splitlines()
    h = c.v1.sha(archive)
    require(lines[-1]==f"verified {n} of {n} ../{archive.name} {h}",archive)
    ref = cloud/("position_test/SDMixPosition" if local else "check_upload/SDMixCloud")/mode
    files = {"bundle.json","origin.json"}
    if local:
        files.add(allocation.as_posix())
    for j in jobs:
        files.update((c.work/j["id"]/k).as_posix() for k in ("train.json","best.pt"))
    with zipfile.ZipFile(archive) as z:
        require(len(z.namelist())==len(files) and set(z.namelist())==files,archive)
        require(all(i.file_size<4*1024**2 for i in z.infolist()) and z.testzip() is None,archive)
        require(z.read("bundle.json")== (ref/"bundle.json").read_bytes(),mode)
        bundle = json.loads(z.read("bundle.json"))
        origin = json.loads(z.read("origin.json"))
        require(bundle["jobs"]==[j["id"] for j in jobs] and bundle["mode"]==mode,mode)
        require(bundle["updates"]==sum(j["updates"] for j in jobs),mode)
        require(bundle["commit"]==origin["commit"]==json.loads(allocation.read_bytes())["head"],mode)
        require(origin["environment"]["config"]==c.v1.sha(ref/"bundle.json"),mode)
        require(lines[2].split()[:2]==["workers",str(origin["workers"])],mode)
        require(len(lines)==n+4,log)
        done = {line.split()[0]:line.split()[1:] for line in lines[3:-1]}
        if local:
            require(z.read(allocation.as_posix())==allocation.read_bytes(),allocation)
        for k,digest in bundle["hashes"].items():
            require(c.v1.sha(ref/k)==digest,k)
            if k!="worker.py" and not (local and k==c.queue.as_posix()):
                require(c.v1.sha(Path(k))==digest,k)
        audit,cache = [],{}
        for j in jobs:
            dest = c.work/j["id"]
            raw = z.read((dest/"train.json").as_posix())
            weights = z.read((dest/"best.pt").as_posix())
            r = json.loads(raw)
            require(r["job"]==j and r["seconds"]>0 and all(0<=v[2]<=1 for v in r["trace"]),j["id"])
            require(done[j["id"]]==[j["method"],str(j["updates"]),str(round(r["seconds"],2))],j["id"])
            require(hashlib.sha256(weights).hexdigest()==r["sha256"],j["id"])
            dest.mkdir(exist_ok=True)
            preserve(dest/"best.pt",weights)
            c.verify(j,r)
            audit.append(replay(j,r,io.BytesIO(weights),cache))
            preserve(dest/"train.json",raw)
            if len(audit)%12==0:
                print(mode,len(audit),"/",n,flush=True)
    require(len(set(r["sha256"] for r in audit))==n,"duplicate weights")
    info = dict(archive=archive.name,sha256=h,log_sha256=c.v1.sha(log),origin=origin,
                updates=bundle["updates"],jobs=n,replay=audit)
    evidence = c.out/(mode+"_cloud.json")
    preserve(evidence,(json.dumps(info,allow_nan=False,indent=2)+"\n").encode())
    print(mode,"verified",n,bundle["updates"],flush=True)
    meta = dict(hashes=c.signature(),cloud=c.v1.sha(evidence),cloud_origin=origin)
    if local:
        stamp = json.loads((c.work/"position-local-origin.json").read_bytes())
        require(stamp["hashes"]==c.signature() and stamp["local_only"]==[j["id"] for j in local],mode)
        require(stamp["driver"]==c.v1.sha(Path("scripts/course_position_local.py")),mode)
        meta["local_origin"] = stamp
        count = sum((c.work/j["id"]/"train.json").exists() for j in local)
        if count<len(local):
            print("HOLD: local position",count,"of",len(local))
            return
    logs = c.out/(mode+"_training.jsonl")
    rows = []
    for j in c.jobs(mode):
        r = json.loads((c.work/j["id"]/"train.json").read_bytes())
        c.verify(j,r)
        rows.append(json.dumps(r,allow_nan=False)+"\n")
    preserve(logs,"".join(rows).encode())
    lock = c.out/(mode+"_lock.json")
    if not lock.exists():
        c.put(lock,dict(origin=meta,sha256=c.v1.sha(logs),end=time.time()))
    record = json.loads(lock.read_bytes())
    require(record["origin"]==meta and record["sha256"]==c.v1.sha(logs),lock)
    print("LOCKED",mode,len(rows),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    c.v.check()
    for name in ("iid","scan","position"):
        if not sys.argv[1:] or name in sys.argv[1:]:
            check(name)
