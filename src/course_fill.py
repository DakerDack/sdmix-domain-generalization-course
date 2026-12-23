"""Frozen, finite course replication queue. Run from the project root."""
import csv
import json
import platform
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from src import full_v2 as v
from src.full_v2 import v1

work = Path(".tools/course_fill")
out = Path("artifacts/course_fill")
config = Path("configs/course_fill.json")
plan = json.loads(config.read_bytes())
queue = out/"jobs.csv"


def jobs(mode):
    if mode not in plan["allowed"]:
        raise ValueError(mode)
    with queue.open(encoding="utf8") as f:
        rows = [r for r in csv.DictReader(f) if r["mode"] == mode]
    for r in rows:
        for k in ["seed","hold","updates","check"]:
            r[k] = int(r[k])
        r["params"] = json.loads(r["params"])
    return rows


def name_of(job):
    return "person" if job["mode"] in ("scan","iid") else job["mode"]


def check_inputs(job):
    name = name_of(job)
    if name not in v.plan["datasets"] or job["manifest"] != v1.sha(v.work/name/"index.json"):
        raise ValueError("Invalid dataset or cache")
    if (job["hold"] not in range(v.plan["datasets"][name]) if job["mode"]!="iid" else job["hold"]!=-1):
        raise ValueError("Invalid direction")


def pair(name,i,k):
    x,y = v.load(name,i,k)
    return x.squeeze(2).numpy(),y.numpy()


def sources(job):
    check_inputs(job)
    name = name_of(job)
    data = []
    for i in range(v.plan["datasets"][name]):
        if i == job["hold"]:
            data.append([None,None,None])
        else:
            data.append([pair(name,i,0),None if job["mode"]=="iid" else pair(name,i,1),None])
    if job["mode"]=="iid":
        # Only segments 1..48, never the final twelve in each activity.
        rng = np.random.default_rng(job["seed"])
        n = job["params"]["segments"]
        for d in data:
            x,y = d[0]
            ids = np.stack([rng.permutation(48)[:n]+48*i for i in range(38)])
            k = round(.8*n)
            d[:2] = [(x[a.flatten()],y[a.flatten()]) for a in (ids[:,:k],ids[:,k:])]
    valid = next(d[1] for d in data if d[1] is not None)
    # V1 always computes a final diagnostic after loading the winning checkpoint.
    # Substitute one source validation example and discard all diagnostic outputs.
    for d in data:
        d[2] = tuple(z[:1] for z in valid)
    if v.schedule([len(d[0][1]) for d in data if d[0] is not None])[1] != job["updates"]:
        raise ValueError("Budget mismatch")
    return data


def put(file,obj):
    with file.open("x",encoding="utf8") as f:
        json.dump(obj,f,allow_nan=False)


def best(job):
    if job["action"]=="reuse":
        return v.work/"runs/person/budget_only"/str(job["hold"])/str(job["seed"])/"best.pt"
    return work/job["id"]/"best.pt"


def verify(job,row):
    t = row["trace"]
    if (row["job"]!=job or row["sha256"]!=v1.sha(best(job)) or
        [a[0] for a in t]!=list(range(job["check"],job["updates"],job["check"]))+[job["updates"]] or
        not np.isfinite(t).all() or max(t,key=lambda a:a[2])[0]!=row["chosen"]):
        raise ValueError("Invalid trace or checkpoint "+job["id"])


def train(job):
    dest = work/job["id"]
    if (dest/"train.json").exists():
        row = json.loads((dest/"train.json").read_bytes())
        verify(job,row)
        return
    dest.mkdir()
    try:
        torch.set_num_threads(2 if job["mode"] in ("person","scan") else 1)
        torch.use_deterministic_algorithms(True)
        check_inputs(job)
        if job["action"]=="reuse":
            d = json.loads(best(job).with_name("result.json").read_bytes())
            r = d["result"]
            if r["params"]!=job["params"] or d["meta"]["recipe"]!="budget_only" or r["prefix_max_diff"]!=0:
                raise ValueError("Not a matched V2 control")
        else:
            v1.c.update(steps=job["updates"],check=job["check"])
            r = v1.fit(sources(job),name_of(job),job["hold"],job["method"],job["seed"],best(job),job["params"])
        row = dict(job=job,**{k:r[k] for k in ("trace","chosen","sha256","seconds","parameters")})
        verify(job,row)
        put(dest/"train.json",row)
        print(job["id"],job["method"],job["updates"],round(r["seconds"],2),flush=True)
    except Exception:
        (dest/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise


def signature():
    files = [config,queue,Path(__file__),Path(v.__file__),Path(v1.__file__),
             v.plan_path,v1.config,v.work/"source.json"]
    return {p.name:v1.sha(p) for p in files}


def run(mode,n):
    if n not in range(1,plan["max_workers"]+1):
        raise ValueError("worker limit")
    block = jobs(mode)
    v.check()
    start = time.time()
    meta = dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                hashes=signature(),python=platform.python_version(),torch=torch.__version__,
                numpy=np.__version__,workers=n,start=start)
    stamp = work/(mode+"-origin.json")
    if stamp.exists():
        if json.loads(stamp.read_bytes())["hashes"] != signature():
            raise ValueError("Code or protocol changed")
    else:
        put(stamp,meta)
    if mode=="shar" and (work/"first.json").exists():
        if json.loads((work/"first.json").read_bytes())["hashes"]!=signature():
            raise ValueError("First fit differs from block")
    lock = out/(mode+"_lock.json")
    if lock.exists():
        raise FileExistsError(lock)
    with ProcessPoolExecutor(max_workers=n) as workers:
        list(workers.map(train,block))
    records = []
    for job in block:
        row = json.loads((work/job["id"]/"train.json").read_bytes())
        verify(job,row)
        records.append(row)
    if signature()!=meta["hashes"]:
        raise ValueError("Changed during training")
    logs = out/(mode+"_training.jsonl")
    with logs.open("x",encoding="utf8",newline="\n") as f:
        for r in records:
            print(json.dumps(r,allow_nan=False),file=f)
    put(lock,dict(origin=json.loads(stamp.read_bytes()),end=time.time(),sha256=v1.sha(logs)))
    print("LOCKED",mode,len(block),round(time.time()-start),flush=True)


if __name__=="__main__":
    work.mkdir(exist_ok=True)
    if sys.argv[1]=="first":
        v.check()
        job = jobs("shar")[0]
        put(work/"first.json",dict(hashes=signature(),commit=subprocess.check_output(
            ["git","rev-parse","HEAD"],text=True).strip()))
        train(job)
    else:
        run(sys.argv[1],int(sys.argv[2]))
