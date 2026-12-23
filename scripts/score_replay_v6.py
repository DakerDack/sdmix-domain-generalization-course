"""Lock every checkpoint before accessing held-out windows. No strict outer reader."""
from pathlib import Path
import json
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src import replay_v6 as v


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write_lines(path,rows):
    with path.open("x",newline="\n") as f:
        for row in rows:
            print(json.dumps(row,allow_nan=False,separators=(",",":")),file=f)


def gate(rows):
    limits = v.c["B"]["gate"]
    results = {}
    mats = {(r["method"],r["hold"],r["seed"]):np.asarray(r["cm"]) for r in rows}
    assert len(mats)==len(rows)==27
    assert all(m.shape==(19,19) and (m>=0).all() and (m.sum(1)==20).all() for m in mats.values())
    for method in ("all","late"):
        deltas,collapse = [],[]
        for h in v.sites:
            base,new = [np.stack([mats[k,h,s] for s in v.seeds]) for k in ("bn",method)]
            deltas.append([100*(v.b.metrics(n)["f1"]-v.b.metrics(b)["f1"]) for b,n in zip(base,new)])
            r0,r1 = [np.array(v.b.metrics(a.sum(0))["recall"])*100 for a in (base,new)]
            collapse.extend([[h,int(k)] for k in np.flatnonzero(
                (r0>=limits["collapse_from_pct"]) & (r1<limits["collapse_below_pct"]))])
        d = np.array(deltas)
        checks = dict(mean=d.mean()>=limits["mean_delta_pp"],
                      minimum=d.mean(1).min()>=limits["min_site_delta_pp"],
                      seeds=(d.mean(0)>0).sum()>=limits["positive_seeds"],
                      sites=(d.mean(1)>0).sum()>=limits["positive_sites"],classes=not collapse)
        results[method] = dict(mean=float(d.mean()),by_site=d.mean(1).tolist(),by_seed=d.mean(0).tolist(),
                               collapse=collapse,failed=[k for k,x in checks.items() if not x])
    eligible = [k for k,r in results.items() if not r["failed"]]
    return dict(results=results,winner=max(eligible,key=lambda k:results[k]["mean"],default=None))


def paths(track):
    return [v.out/(track+"_"+suffix) for suffix in ("training.jsonl","lock.json","scores.jsonl")]


def check_train(track,r):
    assert not r["smoke"] and r["parameters"]==216499
    assert r["seed"] in v.seeds
    positions = v.sites if track=="B" else v.c["A"]["positions"]
    assert r["hold"] in positions and r["sites"]==[s for s in positions if s!=r["hold"]]
    assert r["sizes"]==([1710]*2 if track=="B" else [14470]*4)
    assert (r["period"],r["updates"])==v.t.v.old.schedule(r["sizes"])
    assert [x[0] for x in r["trace"]]==list(range(0,r["updates"],100))+[r["updates"]-1]
    for _,loss,score,values in r["trace"]:
        assert np.isfinite(loss) and len(values)==len(r["sites"]) and all(0<=x<=1 for x in values)
        assert abs(np.mean(values)-score)<1e-12
    best = max(r["trace"],key=lambda x:x[2])
    assert (r["best"],r["step"])==(best[2],best[0])
    assert r["freeze"]==v.sha(v.out/"freeze.json")


def lock(track):
    v.setup()
    training,locked,_ = paths(track)
    rows = []
    for job in v.jobs[track]:
        folder = v.path(track,job)
        r = v.read(folder/"result.json")
        assert (r["method"],r["hold"],r["seed"])==job and r["track"]==track
        check_train(track,r)
        assert r["checkpoint"]==v.sha(folder/"best.pt") and v.read(folder/"trace.json")==r["trace"]
        r["stdout"] = (v.work/(track+"_"+folder.name+".log")).read_text().splitlines()
        rows.append(r)
    write_lines(training,rows)
    v.save(locked,dict(training=v.sha(training),freeze=v.sha(v.out/"freeze.json"),scoring=v.sha(__file__)))


@torch.no_grad()
def evaluate(track):
    v.setup()
    training,locked,scores = paths(track)
    assert v.read(locked)==dict(training=v.sha(training),freeze=v.sha(v.out/"freeze.json"),scoring=v.sha(__file__))
    rows = lines(training)
    assert len(rows)==len(v.jobs[track])
    results = []
    if track=="B":
        for row in lines(v.t.public/"diagnosis.jsonl"):
            h,s = row["job"]
            results.append(dict(method="bn",hold=h,seed=s,checkpoint=row["checkpoint"],
                                cm=row["fixed"]["original"]["unseen"]))
    with (v.work/(track+"_score_started")).open("x") as f:
        f.write(v.sha(locked))
    for r,job in zip(rows,v.jobs[track],strict=True):
        kind,h,seed = job
        assert (r["method"],r["hold"],r["seed"])==job
        p = v.path(track,job)/"best.pt"
        assert r["checkpoint"]==v.sha(p)
        state = torch.load(p,weights_only=True,map_location="cpu")
        assert state["step"]==r["step"]
        net = v.model(kind,v.t.args_for(seed))
        net.load_state_dict(state["weights"])
        net.eval()
        assert all(torch.isfinite(x).all() for x in net.state_dict().values())
        fetch = v.t.source if track=="B" else v.paper
        vals = []
        for site in r["sites"]:
            a,y = fetch(site,"select")
            vals.append(float((v.b.predict([net.network],a)==y).sum())/len(y))
        assert np.allclose(vals,max(r["trace"],key=lambda x:x[2])[3],rtol=0,atol=1e-12)
        x,y = fetch(h,"validate" if track=="B" else "test")
        pred = v.b.predict([net.network],x)
        if track=="B":
            assert torch.equal(pred,v.b.predict([net.network],x,1))
            assert torch.equal(pred,v.b.predict([net.network],x.flip(0),17).flip(0))
        assert all(torch.equal(a,state["weights"][k]) for k,a in net.state_dict().items())
        cm = v.b.cm(y,pred)
        assert (np.array(cm).sum(1)==(20 if track=="B" else 952)).all()
        row = dict(method=kind,hold=h,seed=seed,checkpoint=r["checkpoint"],cm=cm)
        v.save(v.path(track,job)/"score.json",row)
        results.append(row)
    write_lines(scores,results)
    if track=="B":
        decision = gate(results)
        v.save(v.out/"gate.json",decision)
        print(decision)


if __name__=="__main__":
    action,track = sys.argv[1:]
    {"lock":lock,"score":evaluate}[action](track)
