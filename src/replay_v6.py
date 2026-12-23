"""DSADS-only Replay V6. Frozen splits, no target reads during fitting."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src import replay_v5 as t, bn_v5 as b
from src.performance_recovery.common import sha, write

cfg = Path("configs/replay_v6.json")
c = json.loads(cfg.read_text())
out = Path("artifacts/replay_v6")
work = Path(".tools/replay_v6")
groups = c["B"]["groups"]
seeds = c["seeds"]
sites = t.c["sites"]
jobs = {"A":list(product(["bn"],c["A"]["positions"],seeds)),
        "B":list(product(["all","late"],sites,seeds))}


def read(path):
    return json.loads(path.read_text())


def save(path,obj):
    with path.open("x",newline="\n") as f:
        json.dump(obj,f,indent=2,allow_nan=False)
        f.write("\n")


def inputs():
    paths = [cfg,Path(__file__),Path("docs/paper_reproduction/replay_v6_plan.md"),
             Path("src/bn_v5.py"),Path("src/paper_v1.py"),t.public/"freeze.json",
             t.public/"training.jsonl",t.public/"diagnosis.jsonl",out/"history.json"]
    return {**t.fingerprints(),**{p.relative_to(Path.cwd()).as_posix() if p.is_absolute()
                                 else p.as_posix():sha(p) for p in paths}}


def freeze():
    t.setup()
    assert seeds==t.c["seeds"] and t.c["reserved"]==[0,4] and sites==[1,2,3]
    assert c["epochs"]==150 and c["batch_per_site"]==32
    assert t.v.c["seed_split"]==c["A"]["split_seed"] and t.v.c["stride"]==c["A"]["hop"]
    assert c["A"]["window"]==125 and c["A"]["positions"]==list(range(5))
    assert subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()==c["base"]
    env = read(t.public/"freeze.json")
    assert all(sha(t.raw/(k+".npy"))==v for k,v in env["arrays"].items())
    env.update(base=c["base"],files=inputs(),torch=str(torch.__version__),
               numpy=np.__version__,python=sys.version.split()[0])
    save(out/"freeze.json",env)


def setup():
    t.setup()
    if inputs()!=read(out/"freeze.json")["files"]:
        raise RuntimeError("Changed V6 inputs")


def paper(site,part):
    if site not in c["A"]["positions"] or part not in ("train","select","test"):
        raise ValueError("A split")
    x = np.load(t.raw/"dsads_x.npy",mmap_mode="r")[site::5]
    a,y = t.v.windows(x,np.arange(9120))
    assert a.shape==(18088,9,125)
    assert (np.bincount(y)==952).all()
    if part!="test":
        ids = t.v.shuffled(len(y))[int(part=="select")]
        a,y = a[ids],y[ids]
    return torch.from_numpy(np.ascontiguousarray(a,dtype="f"))[:,:,None],torch.from_numpy(y)


def model(kind,args):
    from alg.algs.SDMix import SDMix
    net = SDMix(args)
    for (parent,key),g in zip([(net.featurizer.conv1,"1"),(net.featurizer.conv2,"1"),
                               (net.bottleneck,"bn")],groups[kind],strict=True):
        if g:
            setattr(parent,key,nn.GroupNorm(g,getattr(parent,key).num_features))
    assert sum(p.numel() for p in net.parameters())==216499
    return net


def training_data(track,h):
    if track=="A" and h in c["A"]["positions"]:
        src = [s for s in c["A"]["positions"] if s!=h]
        fetch = paper
    elif track=="B" and h in sites:
        src = [s for s in sites if s!=h]
        fetch = t.source
    else:
        raise PermissionError("Not a development fold")
    train = []
    for i,s in enumerate(src):
        x,y = fetch(s,"train")
        train.append(TensorDataset(x,y,torch.full_like(y,i)))
    return src,train,[fetch(s,"select") for s in src]


def train(track,job,folder,smoke):
    from alg.opt import get_optimizer
    from datautil.mydataloader import InfiniteDataLoader
    kind,h,seed = job
    args = t.args_for(seed)
    src,trainsets,valid = training_data(track,h)
    # Construct loaders in V5 order, keeping their iterator RNG consumption.
    stream = zip(*(InfiniteDataLoader(d,None,32,0) for d in trainsets))
    whole = [DataLoader(d,batch_size=64,shuffle=False) for d in trainsets]
    sizes = [len(d) for d in trainsets]
    period,total = t.v.old.schedule(sizes)
    assert total=={"A":67829,"B":8016}[track]
    if smoke:
        total = 2
    net = model(kind,args)
    opt = get_optimizer(net,net.args)
    logs, losses = [], []
    start = time.monotonic()
    best,guards = -1,0
    for step in range(total):
        batch = next(stream)
        if step%period==0:
            t.fast.update_r(net,whole,19)
            for rr in net.class_r:
                guards += int((rr<t.v.c["guard"]).sum())
                rr.clamp_min_(t.v.c["guard"])
        loss = net.update(batch,opt,None)["class"]
        if not np.isfinite(loss):
            raise FloatingPointError(step)
        losses.append(loss)
        if step%100==0 or step==total-1:
            scores = [b.metrics(t.v.old.confusion(net,a,y,19))["acc"] for a,y in valid]
            score = float(np.mean(scores))
            logs.append([step,float(np.mean(losses)),score,scores])
            losses.clear()
            if score>best:
                best = score
                torch.save(dict(weights=net.state_dict(),step=step),folder/"best.pt")
            if step%1000==0 or step==total-1:
                write(folder/"trace.json",logs)
                print(track,kind,h,seed,step,total,round(time.monotonic()-start,2),flush=True)
    return dict(track=track,method=kind,hold=h,seed=seed,sites=src,smoke=smoke,sizes=sizes,
                period=period,updates=total,best=best,step=max(logs,key=lambda x:x[2])[0],
                guards=guards,trace=logs,checkpoint=sha(folder/"best.pt"),freeze=sha(out/"freeze.json"),
                parameters=sum(p.numel() for p in net.parameters()),seconds=time.monotonic()-start)


def path(track,job,smoke=False):
    return work/("smoke" if smoke else "runs")/track/("%s_%d_%d"%job)


def run(track,job,smoke):
    setup()
    if job not in jobs[track] and not (smoke and track=="B" and job==("bn",1,7)):
        raise PermissionError(job)
    folder = path(track,job,smoke)
    folder.mkdir(parents=True)
    try:
        save(folder/"result.json",train(track,job,folder,smoke))
    except Exception:
        (folder/"failure.txt").write_text(traceback.format_exc())
        raise


def smoke_test(track):
    rows = []
    for k in (groups if track=="B" else ["bn"]):
        job = (k,jobs[track][0][1],7)
        run(track,job,True)
        rows.append(read(path(track,job,True)/"result.json"))
    if track=="B":
        assert rows[0]["trace"]==read(t.public/"smoke.json")["trace"]
    save(out/(track+"_smoke.json"),rows)


def launch(track,workers):
    assert all(r["updates"]==2 for r in read(out/(track+"_smoke.json")))
    def fit(job):
        folder = path(track,job)
        if (folder/"result.json").exists():
            assert read(folder/"result.json")["checkpoint"]==sha(folder/"best.pt")
            return
        log = work/(track+"_"+folder.name+".log")
        with log.open("x") as f:
            subprocess.run([sys.executable,"-B","-m","src.replay_v6","run",track,*map(str,job)],
                           stdout=f,stderr=subprocess.STDOUT,check=True)
        print(track,job,"done",flush=True)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(fit,jobs[track]))


if __name__=="__main__":
    action,*args = sys.argv[1:]
    if action=="freeze":
        freeze()
    elif action=="run":
        track,kind,h,s = args
        run(track,(kind,int(h),int(s)),False)
    elif action=="smoke":
        smoke_test(args[0])
    elif action=="all":
        launch(args[0],int(args[1]))
