"""Collect local outputs or independently recompute the public evidence tables."""
import argparse
import csv
import json
from pathlib import Path
import statistics as st
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.check_full_v2 import read, tab, sha, docs
from src.replay_v3 import work, c, cfg, jobs, key, grid, position_indices

out=Path("artifacts/paper_replay_v3")
source=Path("src/replay_v3.py")
backend=Path("src/replay_fast.py")


def save(file,rows):
    with (out/file).open("w",encoding="utf8",newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r,allow_nan=False,separators=(",",":"))+"\n")


def collect():
    import torch
    if list((work/"runs").rglob("failure.txt")):
        raise ValueError("Inspect failed attempts")
    assert len(list((work/"runs").rglob("result.json")))==len(list(jobs()))
    out.mkdir(exist_ok=True)
    (out/"inputs.json").write_bytes((work/"inputs.json").read_bytes())
    pause=work/"pause_20261222_1057"
    if pause.exists():
        m=read(pause/"manifest.json")
        save("interrupted.jsonl",[dict(**item,progress=read(pause/"interrupted"/item["id"]/"progress.json"))
                                  for item in m["partial"]])
        save("retained.jsonl",m["completed"])
    if (work/"speed.json").exists():
        (out/"speed.json").write_bytes((work/"speed.json").read_bytes())
    save("smoke.jsonl",[read(p) for p in sorted((work/"smoke").rglob("result.json"))])
    payload=[]
    for job in jobs():
        folder=work/"runs"/key(job)
        row=read(folder/"result.json")
        if (folder/"backend.json").exists():
            row["backend"]=read(folder/"backend.json")
        assert row["meta"]==read(folder/"origin.json")
        assert row["checkpoint"]==sha(folder/"best.pt")
        ck=torch.load(folder/"best.pt",weights_only=True,map_location="cpu")
        assert ck["step"]==row["chosen"] and (ck["sigma"]>0).all()
        assert all(torch.isfinite(w).all() for w in ck["weights"].values())
        assert torch.isfinite(ck["mu"]).all() and torch.isfinite(ck["sigma"]).all()
        if job[1]!="scale":
            assert (ck["mu"]==0).all() and (ck["sigma"]==1).all()
        row["stdout"]=(work/"logs"/(key(job)+".log")).read_text().splitlines()
        payload.append(row)
    save("runs.jsonl",payload)


def metrics(cm):
    tp=np.diag(cm)
    assert np.all(cm.sum(1)>0)
    recall=tp/cm.sum(1)
    return dict(acc=float(tp.sum()/cm.sum()),ba=float(recall.mean()),
                f1=float((2*tp/(cm.sum(0)+cm.sum(1))).mean()),recall=recall.tolist())


def records():
    data=read(out/"inputs.json")
    for b in range(3):
        for k,idx in zip(("train","valid","test"),position_indices(b)):
            assert np.array_equal(idx,data[f"p{b}"][k])
    for h,n in enumerate([384,583,304,298]):
        split=data[f"s{h}"]
        assert split["grouped_overlap"]==0 and len(split["train"])==int(.8*n)
        assert sorted(split["train"]+split["valid"])==list(range(n))
    smokes=[json.loads(x) for x in (out/"smoke.jsonl").read_text().splitlines()]
    assert len(smokes)==7 and all(x["meta"]["smoke"] and "acc" not in x for x in smokes)
    allrows={}
    fingerprints=(sha(cfg),sha(source),sha(out/"inputs.json"))
    with (out/"runs.jsonl").open() as f:
        for job,line in zip(jobs(),f,strict=True):
            n,arm,b,h,seed=job
            x=json.loads(line)
            meta=x["meta"]
            assert job not in allrows and tuple(meta["job"])==job and not meta["smoke"]
            assert (meta["config"],meta["code"],meta["inputs"])==fingerprints
            assert x["style"]==("max" if arm=="max" else "avg")
            if arm=="grid":
                idx=b
            elif arm=="search":
                idx=max(range(len(grid)),key=lambda i:allrows[n,"grid",i,h,c["seed_search"]]["validation"])
            else:
                idx=None
            assert idx==x["selection"]
            assert x["params"]==list(c["default"] if idx is None else grid[idx])
            shar=n=="shar"
            domains=[i for i in range(4 if shar else 5) if i!=h]
            def item(i,k):
                return data[f"s{i}_{k}" if shar else f"p{b}_{i}_{k}"]
            train=[item(i,"half" if arm=="half" else 0)["n"] for i in domains]
            assert train==x["train"] and [item(i,1)["n"] for i in domains]==x["valid"]
            total=min(train)*c["epochs"]//c["batch"]+1
            assert total==x["updates"] and x["period"]==min(train)//c["batch"]
            assert [t[0] for t in x["trace"]]==sorted(set(range(0,total,c["check"]))|{total-1})
            for t,loss,score,vals in x["trace"]:
                assert np.isfinite(loss) and len(vals)==len(domains) and all(0<=v<=1 for v in vals)
                assert abs(np.mean(vals)-score)<1e-12
            best=max(x["trace"],key=lambda t:t[2])
            assert (best[0],best[2])==(x["chosen"],x["validation"])
            if arm=="grid":
                assert all(k not in x for k in ("acc","confusion","recall","f1","ba"))
            else:
                cm=np.asarray(x["confusion"])
                assert np.issubdtype(cm.dtype,np.integer) and np.all(cm>=0)
                assert np.array_equal(cm.sum(1),item(h,2)["counts"])
                for k,v in metrics(cm).items():
                    np.testing.assert_allclose(x[k],v,atol=1e-12,rtol=0)
            allrows[job]=x
    assert len({x["meta"]["commit"] for x in allrows.values()})==1
    if (out/"speed.json").exists():
        proof=read(out/"speed.json")
        assert proof["code"]==sha(backend)
        assert {t["arm"] for t in proof["tests"]}=={"raw","half","max"}
        assert all(t["rng_equal"] and t["max_radius_diff"]==0 and t["identical_gradient_loss_weight_steps"]==5
                   for t in proof["tests"])
        for job,r in allrows.items():
            if "backend" in r:
                assert job[0]=="position" and r["backend"]["cpu_fast_sha"]==proof["code"]
    if (out/"interrupted.jsonl").exists():
        lookup={key(j):x for j,x in allrows.items()}
        retained=[json.loads(line) for line in (out/"retained.jsonl").read_text().splitlines()]
        assert len(retained)==259
        for item in retained:
            assert lookup[item["id"]]["checkpoint"]==item["checkpoint"]
        paused=[json.loads(line) for line in (out/"interrupted.jsonl").read_text().splitlines()]
        assert len(paused)==5
        for item in paused:
            assert lookup[item["id"]]["trace"][:len(item["progress"])]==item["progress"]
        print("Reproduced",sum(len(t["progress"]) for t in paused),"interrupted checkpoints")
    return allrows


def verify(publish=False):
    rows=records()
    search=[]
    individual=[]
    for (n,arm,b,h,s),r in rows.items():
        common=dict(hold=h,seed=s,alpha=r["params"][0],top=r["params"][1],gamma=r["params"][2],
                    updates=r["updates"],selected=r["chosen"]+1,valid=100*r["validation"],
                    guards=r["guards"],seconds=r["seconds"],checkpoint=r["checkpoint"])
        if arm=="grid":
            search.append(dict(index=b,**common))
        else:
            individual.append(dict(data=n,arm=arm,block=b,**common,acc=100*r["acc"],ba=100*r["ba"],
                                   f1=100*r["f1"],zero_recall=r["recall"].count(0)))
    assert (len(search),len(individual))==(c["search_fit_count"],c["final_fit_count"])
    tab(out/"search.csv",search,publish)
    tab(out/"individual.csv",individual,publish)
    old={(x["meta"]["name"],x["meta"]["hold"],x["meta"]["seed"]):x["result"]
         for x in read(Path("artifacts/paper_full_v2/runs.json")) if x["meta"]["recipe"]=="ported"}
    with (docs/"comparison.csv").open(encoding="utf-8-sig") as f:
        paper={(r["data"],r["target"]):float(r["paper_acc_pct"]) for r in csv.DictReader(f)
               if r["method"]=="SDMix" and r["data"] in ("SHAR","DSADS_position")}
    summary=[]
    classes=[]
    for n,arm,blocks in ([("shar",a,[0]) for a in c["shar_arms"]]+
                         [("position",a,[2]) for a in c["position_arms"]]+[("position","raw_all",[0,1,2])]):
        folds=4 if n=="shar" else 5
        pool=[]
        for h in range(folds):
            for seed in c["seeds"]:
                group=[rows[n,"raw" if arm=="raw_all" else arm,b,h,seed] for b in blocks]
                cm=sum(np.asarray(r["confusion"]) for r in group)
                m=metrics(cm)
                valid=st.mean(r["validation"] for r in group)
                pool.append(dict(hold=h,seed=seed,acc=100*m["acc"],ba=100*m["ba"],f1=100*m["f1"],
                                 valid=100*valid,zero=m["recall"].count(0),v2=100*old[n,h,seed]["acc"]))
                for k,row in enumerate(cm):
                    classes.append(dict(data=n,arm=arm,hold=h,seed=seed,category=k,support=int(row.sum()),
                                        correct=int(row[k]),recall=100*m["recall"][k]))
        for h in [*range(folds),"-"]:
            items=[r for r in pool if h=="-" or h==r["hold"]]
            avg={k:st.mean(r[k] for r in items) for k in ("valid","acc","ba","f1","zero","v2")}
            acc=[st.mean(r["acc"] for r in items if r["seed"]==s) for s in c["seeds"]]
            ref=paper["SHAR" if n=="shar" else "DSADS_position",str(h)]
            base=avg.pop("v2")
            summary.append(dict(data=n,arm=arm,hold=h,**avg,sd=st.stdev(acc),
                                v2=base if arm!="raw_all" else "",
                                delta=avg["acc"]-base if arm!="raw_all" else "",
                                paper=ref,gap=avg["acc"]-ref,**dict(zip(("seed7","seed17","seed27"),acc))))
    tab(out/"classes.csv",classes,publish)
    tab(docs/"replay_v3.csv",summary,publish)
    print(len(search),"source fits,",len(individual),"scored fits,",sum(x["updates"] for x in rows.values()),
          "updates,",round(sum(x["seconds"] for x in rows.values())/3600,2),"aggregate fit hours")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--collect",action="store_true")
    do_collect=parser.parse_args().collect
    if do_collect:
        collect()
    verify(do_collect)
