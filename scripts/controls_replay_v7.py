"""Locked V7 probes and a gated, single-change CE control on source positions."""
from concurrent.futures import ThreadPoolExecutor
import importlib
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.replay_v7 import v, out, work, load, lines, write_lines, records, key

config = Path("configs/replay_v7_controls.json")
controls = v.read(config)
bn = [r for r in records() if r["method"]=="bn"]


def wrong_clip(logits,y,weight):
    # d(p_y - p_j)/df for the linear classifier, with j the winning wrong class.
    p = logits.softmax(1)
    j = p.argmax(1)
    wrong = j!=y
    i = torch.arange(len(y))
    a,b = p[i,y,None],p[i,j,None]
    mean = p@weight
    grad = a*(weight[y]-mean)-b*(weight[j]-mean)
    distance = (a-b).flatten()/(grad.norm(dim=1)+1e-8)
    return int(wrong.sum()),int((wrong & (distance < -30000)).sum())


def trigger(rows,gradients):
    t = controls["ce_trigger"]
    result = {}
    for site in v.sites:
        hits = []
        for r in rows:
            if r["hold"]!=site:
                continue
            batches = gradients[r["job"]]
            m,c = [sum(b[k]["silent"] for b in batches) for k in ("margin","ce")]
            ok = (m>0 and c<=m*(1-t["min_training_silent_reduction"]) and r["wrong"]>0 and
                  r["clipped"]>=r["wrong"]*t["min_wrong_clipped_fraction"])
            if ok:
                hits.append(r["seed"])
        result[str(site)] = hits
    return dict(hits=result,eligible=all(len(a)>=t["min_seeds_per_site"] for a in result.values()))


@torch.no_grad()
def probe():
    rows = []
    for r in records():
        if r["method"]=="all":
            continue
        net = load(r)
        h = r["hold"]
        x,y = v.t.source(h,"validate")
        meta = dict(job=key(r),hold=h,seed=r["seed"])
        if r["method"]=="bn":
            logits = torch.cat([net.predict(a) for a in x.split(64)])
            wrong,clipped = wrong_clip(logits,y,net.classifier.fc.weight)
            rows.append(dict(**meta,wrong=wrong,clipped=clipped))
        else:
            net.featurizer.conv2[1].bias.zero_()
            pred = v.b.predict([net.network],x)
            dead = int((net.featurizer(x)==0).all(1).sum())
            rows.append(dict(**meta,cm=v.b.cm(y,pred),dead=dead))
    g = {r["job"]:r["batches"] for r in lines(out/"gradients.jsonl")}
    test = trigger(rows[:9],g)
    v.save(out/"probe.json",dict(rows=rows,trigger=test))
    print(test,[(r["wrong"],r["clipped"]) for r in rows[:9]])


def fingerprint():
    return {p.as_posix():v.sha(p) for p in [Path("configs/replay_v7.json"),config,
        Path("src/replay_v7.py"),Path("scripts/controls_replay_v7.py"),
        Path("scripts/gradient_replay_v7.py"),Path("scripts/trace_replay_v7.py"),
        Path("docs/paper_reproduction/replay_v7_plan.md"),v.out/"freeze.json",
        v.out/"B_training.jsonl",v.out/"B_scores.jsonl",out/"fixed.jsonl",out/"gradients.jsonl"]}


def ready():
    if v.read(out/"lock.json")!=fingerprint() or not v.read(out/"probe.json")["trigger"]["eligible"]:
        raise PermissionError("Locked source diagnostics required")


class CE:
    def __init__(self,*args,**kwargs):
        pass

    def __call__(self,logits,y,features):
        return F.cross_entropy(logits,y,reduction="none")


def fit(r):
    ready()
    path = work/("ce_"+key(r))
    path.mkdir()
    with patch.object(importlib.import_module("alg.algs.SDMix"),"LargeMarginLoss",CE):
        row = v.train("B",("bn",r["hold"],r["seed"]),path,False)
    assert all(row[k]==r[k] for k in ("sites","updates","parameters","period","sizes"))
    row.update(method="bn_ce",parent_freeze=row.pop("freeze"),freeze=v.sha(out/"lock.json"))
    v.save(path/"result.json",row)


def launch(r):
    with (work/("ce_"+key(r)+".log")).open("x") as f:
        subprocess.run([sys.executable,"-B",__file__,key(r)],check=True,stdout=f,stderr=subprocess.STDOUT)
    print(key(r),"done",flush=True)


@torch.no_grad()
def score():
    ready()
    rows = []
    for r in bn:
        path = work/("ce_"+key(r))
        item = v.read(path/"result.json")
        assert item["freeze"]==v.sha(out/"lock.json") and item["checkpoint"]==v.sha(path/"best.pt")
        assert item["step"]==max(item["trace"],key=lambda a:a[2])[0]
        assert (item["hold"],item["seed"])==(r["hold"],r["seed"])
        item["stdout"] = (work/("ce_"+key(r)+".log")).read_text().splitlines()
        rows.append(item)
    write_lines(out/"ce_training.jsonl",rows)
    results = []
    for r,item in zip(bn,rows,strict=True):
        net = load(r)
        state = torch.load(work/("ce_"+key(r))/"best.pt",weights_only=True)
        assert state["step"]==item["step"]
        net.load_state_dict(state["weights"])
        x,y = v.t.source(r["hold"],"validate")
        pred = v.b.predict([net.network],x)
        results.append(dict(job=key(r),checkpoint=item["checkpoint"],cm=v.b.cm(y,pred)))
    write_lines(out/"ce_scores.jsonl",results)


if __name__=="__main__":
    v.setup()
    action = sys.argv[1]
    if action=="probe":
        v.save(out/"lock.json",fingerprint())
        probe()
    elif action=="fit":
        ready()
        with ThreadPoolExecutor(int(sys.argv[2])) as pool:
            list(pool.map(launch,bn))
    elif action=="score":
        score()
    else:
        fit({key(r):r for r in bn}[action])
