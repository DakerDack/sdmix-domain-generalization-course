"""Only the 24 Fig. 8d/e Semantic fits. No target evaluation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback

sys.path.insert(0, str(Path.cwd()))
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from src import usc68 as u

root = Path(".tools/semantic8")
out = Path("artifacts/semantic8")
original = Path("artifacts/usc68/plan.json")
pilot = "t5-2-Semantic-7"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def publish(path, obj):
    if path.exists():
        if json.loads(path.read_bytes()) != obj:
            raise ValueError(f"Different frozen record {path}")
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=2)+"\n", encoding="utf8", newline="\n")
    tmp.rename(path)


def contract():
    old = json.loads(original.read_bytes())
    assert sha(Path("artifacts/usc68/cloud.sha256")) == json.loads(Path("artifacts/usc68/locked.json").read_bytes())["manifest"]
    for line in Path("artifacts/usc68/cloud.sha256").read_text().splitlines():
        h, name = line.split("  ")
        if name.startswith(("src/", "configs/", "artifacts/", ".tools/recovery/", ".tools/usc68/cache/")):
            assert sha(Path(name)) == h, name
    jobs = []
    for j in old["jobs"]:
        if j["method"] != "SDMix":
            continue
        tag = "t"+str(j["table"])+"-"
        keys = [tag+str(i) for i in range(4) if i != j["hold"]]
        assert j["sources"] == keys
        assert j["updates"] == min(old["files"][k+"-0.npz"]["n"] for k in keys)*150//32+1
        jobs.append(dict(j, method="Semantic", id=j["id"].replace("SDMix","Semantic")))
    assert len(jobs) == len({j["id"] for j in jobs}) == 24
    assert sum(j["updates"] for j in jobs) == 655182
    return dict(jobs=jobs, pilot=pilot, inputs={p:sha(Path(p)) for p in [
        "scripts/semantic8_train.py","artifacts/usc68/cloud.sha256","artifacts/usc68/plan.json",
        "configs/usc68.json","configs/paper_v1.json","src/usc68.py","src/paper_v1.py",
        "artifacts/course_final/matrix.csv","artifacts/course_final/figures.csv"]},
        env=dict(torch=str(torch.__version__),numpy=np.__version__,python=platform.python_version(),
                 system=platform.system(),machine=platform.machine(),threads=1),
        loss="USC68 SDMix semantic weights, replace margin by CE only",
        selection="first maximum mean of three source validation accuracies, every 100 updates and last")


def semantic(logits,b,partner,lam,r):
    rad = r.gather(1,b)
    w = lam*rad/(lam*rad+(1-lam)*rad[partner])
    def ce(t):
        return F.cross_entropy(logits,t.flatten(),reduction="none").reshape_as(b)
    return (w*ce(b)+(1-w)*ce(b[partner])).mean()


def check(job, sig):
    folder = root/job["id"]
    row = json.loads((folder/"train.json").read_bytes())
    assert row["job"] == job and row["signature"] == sig and sha(folder/"best.pt") == row["sha256"]
    trace = row["trace"]
    assert [a[0] for a in trace] == list(range(100,job["updates"],100))+[job["updates"]]
    assert all(len(a[3]) == 3 and abs(np.mean(a[3])-a[1]) < 1e-12 and
               all(0<=v<=1 for v in a[3]) and np.isfinite(a[2]).all() for a in trace)
    assert [json.loads(line)[0] for line in (folder/"progress.jsonl").read_bytes().splitlines()] == trace
    best = max(trace,key=lambda a:a[1])
    ck = torch.load(folder/"best.pt",map_location="cpu",weights_only=True)
    assert ck["chosen"] == best[0] == row["chosen"] and ck["val"] == best[1]
    _, valid, mu, sd = u.inputs(job)
    assert torch.equal(ck["mu"],mu) and torch.equal(ck["sigma"],sd)
    net = u.network(valid[0][0].shape[-1],12 if job["table"]==4 else 6)
    net.load_state_dict(ck["weights"])
    assert [int((u.predict(net,a,False)==b).sum())/len(b) for a,b in valid] == best[3]
    return row


def fit(job,sig,folder):
    start = time.monotonic()
    torch.manual_seed(job["seed"])
    rng = np.random.default_rng(job["seed"])
    train,valid,mu,sd = u.inputs(job)
    x,y = map(list,zip(*train))
    classes = 12 if job["table"]==4 else 6
    n,bs = len(x),u.plan["batch"]
    assert n==3 and bs==32 and u.plan["check"]==100
    par = u.plan["params"]
    net = u.network(x[0].shape[-1],classes)
    nn.Linear(256,n)  # Consume the same unused domain-head initialization as USC68.
    opt = torch.optim.Adam(net.parameters(),lr=u.v1.c["lr"],weight_decay=u.v1.c["wd"],betas=(.5,.9))
    trace,best,offset,elapsed = [],None,0,0.
    resume = folder/"resume.pt"
    if resume.exists():
        state = torch.load(resume,map_location="cpu",weights_only=True)
        assert state["signature"] == sig and state["job"] == job
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        torch.set_rng_state(state["torch"])
        rng.bit_generator.state = state["rng"]
        trace,best,offset,elapsed = (state[k] for k in ("trace","best","offset","elapsed"))
        assert offset % 100 == 0
    progress = folder/"progress.jsonl"
    if progress.exists():
        previous = progress.rename(folder/f"interrupted-{time.time_ns()}.jsonl")
        lines = previous.read_bytes().splitlines()[:len(trace)]
        assert [json.loads(line)[0] for line in lines] == trace
        progress.write_bytes(b"".join(line+b"\n" for line in lines))
    for index in range(offset,job["updates"]):
        net.train()
        if index%100==0:
            r = u.v1.radii(net,x,y,par["radius"],classes)
        ids = [rng.integers(len(v),size=bs) for v in x]
        a = torch.stack([v[i] for v,i in zip(x,ids)])
        b = torch.stack([v[i] for v,i in zip(y,ids)])
        opt.zero_grad()
        order = torch.randperm(n)
        partner = torch.empty_like(order)
        partner[order] = order.roll(1)
        lam = torch.tensor(rng.beta(par["alpha"],par["alpha"],n),dtype=torch.float32)[:,None]
        z = net[:2]((a[partner]+lam[:,:,None,None,None]*(a-a[partner])).flatten(0,1))
        obj = semantic(net[2](z),b,partner,lam,r)
        if not torch.isfinite(obj):
            raise ValueError("Nonfinite CE")
        obj.backward()
        opt.step()
        at = index+1
        if at%100 and at!=job["updates"]:
            continue
        acc = [int((u.predict(net,v,False)==t).sum())/len(t) for v,t in valid]
        val = float(np.mean(acc))
        trace.append([at,val,[obj.item()],acc])
        seconds = elapsed+time.monotonic()-start
        with progress.open("a",encoding="utf8") as f:
            print(json.dumps([trace[-1],seconds],allow_nan=False),file=f)
        if best is None or val>best["val"]:
            best = dict(weights={k:a.clone() for k,a in net.state_dict().items()},
                        mu=mu,sigma=sd,chosen=at,val=val)
        if at%2000==0 and at!=job["updates"]:
            u.atomic(resume,dict(signature=sig,job=job,offset=at,net=net.state_dict(),opt=opt.state_dict(),
                     elapsed=seconds,torch=torch.get_rng_state(),rng=rng.bit_generator.state,trace=trace,best=best))
    u.atomic(folder/"best.pt",best)
    publish(folder/"train.json",dict(job=job,signature=sig,trace=trace,chosen=best["chosen"],
            sha256=sha(folder/"best.pt"),parameters=sum(p.numel() for p in net.parameters()),seconds=seconds))


def run(job):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    sig = sha(out/"plan.json")
    folder = root/job["id"]
    folder.mkdir(exist_ok=True)
    try:
        if not (folder/"train.json").exists():
            print("START",job["id"],flush=True)
            fit(job,sig,folder)
        row = check(job,sig)
        print("VERIFIED",job["id"],row["chosen"],round(row["seconds"],1),flush=True)
    except Exception:
        (folder/f"error-{time.time_ns()}.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Checks cannot be disabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("phase",choices=["plan","pilot","rest"])
    parser.add_argument("--workers",type=int,default=12)
    args = parser.parse_args()
    out.mkdir(exist_ok=True)
    root.mkdir(exist_ok=True)
    plan = contract()
    if args.phase=="plan":
        publish(out/"plan.json",plan)
        sys.exit()
    assert plan == json.loads((out/"plan.json").read_bytes()) and not (out/"lock.json").exists()
    jobs = plan["jobs"]
    first = next(j for j in jobs if j["id"]==pilot)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.phase=="pilot":
        run(first)
    else:
        sig = sha(out/"plan.json")
        check(first,sig)
        rest = sorted([j for j in jobs if j!=first],key=lambda j:(j["table"],-j["updates"]))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(run,rest))
        assert contract()==plan
        rows = [check(j,sig) for j in jobs]
        log = out/"training.jsonl"
        with log.open("xb") as f:
            for row in rows:
                f.write((json.dumps(row,allow_nan=False)+"\n").encode())
        publish(out/"lock.json",dict(plan=sig,training=sha(log),weights={r["job"]["id"]:r["sha256"] for r in rows}))
