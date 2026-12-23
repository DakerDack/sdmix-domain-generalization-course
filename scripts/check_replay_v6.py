"""Rebuild public tables from locked training logs and raw confusion counts."""
import csv
import io
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import score_replay_v6 as score
from scripts.check_replay_v5 import activities
from src import replay_v6 as v


def table(track,name,rows,save):
    stream = io.StringIO()
    writer = csv.DictWriter(stream,fieldnames=rows[0],lineterminator="\n")
    writer.writeheader()
    for item in rows:
        writer.writerow({k:round(float(a),6) if isinstance(a,(np.floating,float)) else a for k,a in item.items()})
    path = v.out/(track+"_"+name+".csv")
    if save:
        with path.open("x",newline="") as f:
            f.write(stream.getvalue())
    else:
        assert path.read_text()==stream.getvalue(),path


def validate(track,local):
    training,locked,scores = score.paths(track)
    assert v.inputs()==v.read(v.out/"freeze.json")["files"]
    assert v.read(locked)==dict(training=v.sha(training),freeze=v.sha(v.out/"freeze.json"),
                                 scoring=v.sha(score.__file__))
    rows = score.lines(training)
    refs = {}
    for r,job in zip(rows,v.jobs[track],strict=True):
        score.check_train(track,r)
        assert job==(r["method"],r["hold"],r["seed"]) and r["track"]==track
        refs[job] = r["checkpoint"]
        if local:
            folder = v.path(track,job)
            assert v.sha(folder/"best.pt")==r["checkpoint"]
            assert r["trace"]==v.read(folder/"trace.json")
            assert r.pop("stdout")== (v.work/(track+"_"+folder.name+".log")).read_text().splitlines()
            assert r==v.read(folder/"result.json")
    results = score.lines(scores)
    if track=="B":
        old = score.lines(v.t.public/"diagnosis.jsonl")
        for r,d in zip(results[:9],old,strict=True):
            assert r["cm"]==d["fixed"]["original"]["unseen"]
            assert [r["hold"],r["seed"]]==d["job"] and r["method"]=="bn"
            refs[("bn",*d["job"])] = d["checkpoint"]
        assert score.gate(results)==v.read(v.out/"gate.json")
        known = score.lines(v.out/"B_known.jsonl")
        static = score.lines(v.out/"B_static.jsonl")
        assert len(static)==54
        for i,(r,q) in enumerate(zip(results,known,strict=True)):
            assert all(q[k]==r[k] for k in ("method","seed","hold"))
            cm = np.asarray(q["cm"])
            assert cm.shape==(19,19) and (cm.sum(1)==40).all() and cm.min()>=0
            assert q["parameters"]==216499 and q["max_logit_difference"]<0.001
            pair = static[2*i:2*i+2]
            assert [a["site"] for a in pair]==[s for s in v.sites if s!=r["hold"]]
            assert np.array_equal(cm[:4].sum(0),np.sum([a["labels"] for a in pair],axis=0))
            for a,site in zip(pair,q["static_scatter"],strict=True):
                assert all(a[k]==q[k] for k in ("method","seed","hold"))
                assert a["stats"]["input"]["unique"]==80
                if site[-1]["ratio"] is None:
                    assert site[-1]["within"]==site[-1]["between"]==0
                    assert a["stats"]["conv2_2"]["zero_rows"]==80
                    assert a["stats"]["embedding"]["unique"]==1
    for r in results:
        job = (r["method"],r["hold"],r["seed"])
        assert r["checkpoint"]==refs.pop(job)
        cm = np.array(r["cm"])
        assert cm.shape==(19,19) and cm.dtype.kind=="i" and cm.min()>=0
        assert (cm.sum(1)==(952 if track=="A" else 20)).all()
        if local and job in v.jobs[track]:
            assert r==v.read(v.path(track,job)/"score.json")
    assert not refs
    print(track,len(rows),sum(r["updates"] for r in rows),sum(r["seconds"] for r in rows),
          "guards",sum(r["guards"] for r in rows))
    return results


def stats(track,results,save):
    pairs,classes,summary = [],[],[]
    metrics = {(r["method"],r["hold"],r["seed"]):v.b.metrics(r["cm"]) for r in results}
    for (k,h,s),m in metrics.items():
        base = metrics["bn",h,s]
        meta = dict(method=k,hold=h,seed=s)
        vals = {a:m[a]*100 for a in ("acc","f1","ba")}
        if track=="B":
            vals.update({"delta_"+a:100*(m[a]-base[a]) for a in ("acc","f1","ba")})
        else:
            vals["delta_paper_acc"] = vals["acc"]-v.c["A"]["paper_accuracy"][h]
        pairs.append(dict(**meta,**vals))
        for i,name in enumerate(activities):
            classes.append(dict(**meta,label=i,activity=name,recall=m["recall"][i]*100,
                                delta_bn=(m["recall"][i]-base["recall"][i])*100))
    for method in (["bn"] if track=="A" else v.groups):
        for h in [*(v.c["A"]["positions"] if track=="A" else v.sites),"mean"]:
            group = [r for r in pairs if r["method"]==method and (h=="mean" or r["hold"]==h)]
            row = dict(method=method,hold=h)
            for a in vals:
                x = [np.mean([r[a] for r in group if r["seed"]==s]) for s in v.seeds]
                row[a] = np.mean(x)
                row[a+"_sd"] = np.std(x,ddof=1)
                if a.startswith("delta"):
                    row[a+"_negative_pairs"] = sum(r[a]<0 for r in group)
            summary.append(row)
    for name,rows in [("pairs",pairs),("classes",classes),("summary",summary)]:
        table(track,name,rows,save)


if __name__=="__main__":
    for track in ("B","A"):
        if "--track" in sys.argv and track!=sys.argv[sys.argv.index("--track")+1]:
            continue
        stats(track,validate(track,"--local" in sys.argv),"--collect" in sys.argv)
