"""Verify archived paired runs without fetching any signal. --collect requires local runs."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.check_full_v2 import read, sha, tab
from scripts.check_replay_v3 import metrics
from src import radius_v4 as r

out = Path("artifacts/radius_v4")
paper = {"shar":[65.80,59.86,74.45,47.99], "position":[47.50,36.10,42.53,34.52,30.93]}
sites = ["T","RA","LA","RL","LL"]
activities = ["sitting","standing","lying_back","lying_right","upstairs","downstairs",
              "elevator_still","elevator_moving","parking_walk","treadmill_flat","treadmill_incline",
              "treadmill_run","stepper","cross_trainer","cycling_horizontal","cycling_vertical",
              "rowing","jumping","basketball"]


def describe(rows, publish):
    labels = {"shar":read(out/"inputs.json")["shar"]["classes"], "position":activities}
    directions, classes = [], []
    for name, arm in [("shar","raw"),("shar","balanced"),("position","raw")]:
        for h, score in enumerate(paper[name]):
            group = [x for (d,a,b,i,s),x in rows.items() if (d,a,i)==(name,arm,h)]
            assert len(group) == (3 if name=="shar" else 9)
            cm = np.sum([x["confusion"] for x in group], axis=0)
            m = metrics(cm)
            args = dict(data=name, arm=arm, hold=h, domain=r.v.c["shar_users"][h] if name=="shar" else sites[h])
            directions.append(dict(**args, paper_by_index=score, acc=100*m["acc"],
                                   delta_pp=100*m["acc"]-score, pooled_macro_f1=100*m["f1"],
                                   validation=100*float(np.mean([x["validation"] for x in group])),
                                   zero_recall=m["recall"].count(0.), distinct_events=int(cm.sum()//3)))
            for k, activity in enumerate(labels[name]):
                row = cm[k].copy()
                correct = row[k]
                row[k] = 0
                j = row.argmax()
                classes.append(dict(**args, label=k, activity=activity, support_x3=int(cm[k].sum()),
                                    recall=100*m["recall"][k], hits=int(correct), predictions=int(cm[:,k].sum()),
                                    errors=int(row.sum()), error_pp=float(100*row.sum()/cm.sum()),
                                    top_error=labels[name][j] if row[j] else "", count=int(row[j])))
    tab(out/"directions.csv",directions,publish)
    tab(out/"classes.csv",classes,publish)


def check_sources(refs):
    audit = read(out/"inputs.json")
    previous = read(Path("artifacts/paper_full_v2/audit.json"))
    for item, old in zip(audit["shar"]["domains"], previous["shar"], strict=True):
        assert all(item[k]==v for k,v in old.items())
        assert item["grouped"]["valid_overlap"] == item["grouped"]["shared_frames"] == 0
    assert all(audit["position"][k]==v for k,v in previous["dsads"].items())
    assert audit["position"]["synchronous_shared"]==0
    source = list(csv.DictReader((out/"source_fit.csv").read_text().splitlines()))
    expected = {j for j in refs if j[1] in ("raw","balanced")}
    for row in source:
        job = (row["data"],row["arm"],int(row["block"]),int(row["hold"]),int(row["seed"]))
        expected.remove(job)
        ref = refs[job]
        assert row["checkpoint"]==ref["checkpoint"] and int(row["selected"])==ref["chosen"]
        assert abs(float(row["valid"])-ref["validation"]*100)<1e-6
        assert abs(float(row["archived_target"])-ref["acc"]*100)<1e-6
        assert int(row["train_n"])==sum(ref["train"])
        assert all(0<=int(row[k])<=int(row["wrong"])<=int(row["train_n"])
                   for k in ("wrong_zero_grad","wrong_clipped","wrong_conf99"))
    assert not expected
    expected = {j for j in refs if j[:2]==("position","raw")}
    for row in csv.DictReader((out/"batches.csv").read_text().splitlines()):
        job = ("position","raw",int(row["block"]),int(row["hold"]),int(row["seed"]))
        expected.remove(job)
        assert row["checkpoint"]==refs[job]["checkpoint"] and int(row["n"])==sum(refs[job]["train"])
        assert all(0<=int(row[k])<=int(row["n"]) for k in ("single_hits","mixed_hits"))
    assert not expected


def collect():
    assert not list(r.root.rglob("failure.txt"))
    assert len(list((r.root/"runs").glob("*/result.json"))) == len(r.jobs)
    payload = []
    for job in r.jobs:
        folder = r.root/"runs"/r.v.key(job)
        x = read(folder/"result.json")
        assert x["meta"] == read(folder/"origin.json")
        assert x["checkpoint"] == sha(folder/"best.pt")
        ck = torch.load(folder/"best.pt", weights_only=True, map_location="cpu")
        assert ck["step"] == x["chosen"] and (ck["mu"]==0).all() and (ck["sigma"]==1).all()
        assert all(torch.isfinite(w).all() for w in ck["weights"].values())
        x["stdout"] = (r.root/(r.v.key(job)+".log")).read_text().splitlines()
        payload.append(x)
    smoke = [read(r.root/"smoke"/r.v.key(r.jobs[i])/"result.json") for i in (0,3)]
    r.v.write(out/"smoke.json",smoke)
    (out/"runs.jsonl").write_bytes("".join(json.dumps(x,allow_nan=False,separators=(",",":"))+"\n"
                                         for x in payload).encode())


def verify(refs, publish):
    for i, x in zip((0,3),read(out/"smoke.json"),strict=True):
        assert tuple(x["meta"]["job"]) == r.jobs[i] and x["meta"]["smoke"]
        assert x["trace"][0] == refs[r.jobs[i]]["trace"][0] and "confusion" not in x
    pairs, groups = [], {}
    paths = dict(plan=r.plan, runner=Path(r.__file__), fast=Path(r.fast.__file__),
                 config=r.v.cfg, code=Path(r.v.__file__), inputs=r.archive.parent/"inputs.json")
    for job, line in zip(r.jobs,(out/"runs.jsonl").read_text().splitlines(),strict=True):
        base, x = refs[job], json.loads(line)
        meta = x["meta"]
        assert tuple(meta["job"]) == job and not meta["smoke"] and meta["baseline"] == base["checkpoint"]
        assert all(meta[k]==sha(p) for k,p in paths.items())
        assert all(meta[k]==base["meta"][k] for k in ["code","config","inputs","torch","numpy","python"])
        assert all(x[k]==base[k] for k in ["train","valid","updates","period","params","parameters","style"])
        assert x["updates"] == min(x["train"])*150//32+1
        assert [t[0] for t in x["trace"]] == sorted(set(range(0,x["updates"],100))|{x["updates"]-1})
        for _, loss, score, vals in x["trace"]:
            assert np.isfinite(loss) and len(vals)==len(x["train"]) and abs(np.mean(vals)-score)<1e-12
            assert all(0<=v<=1 for v in vals)
        best = max(x["trace"],key=lambda t:t[2])
        assert (x["chosen"],x["validation"])==(best[0],best[2])
        cm = np.asarray(x["confusion"])
        assert np.issubdtype(cm.dtype,np.integer) and (cm>=0).all()
        np.testing.assert_array_equal(cm.sum(1),np.sum(base["confusion"],axis=1))
        groups.setdefault(job[:4],[]).append([np.asarray(base["confusion"]),cm])
        for k, value in metrics(cm).items():
            np.testing.assert_allclose(x[k],value,rtol=0,atol=1e-12)
        assert len(x["initial"])==len(x["train"])
        a, b = [np.ravel([d[key] for d in x["initial"]]) for key in ("batch_max","global_mean")]
        assert (a+1e-5>=b).all() and (b>=0).all()
        pair = dict(data=job[0], block=job[2], hold=job[3], seed=job[4], updates=x["updates"],
                    v3_step=base["chosen"], v4_step=x["chosen"], initial_median_ratio=float(np.median(a[b>0]/b[b>0])))
        for k in ("validation","acc","ba","f1"):
            pair.update({"v3_"+k:100*base[k],"v4_"+k:100*x[k],"delta_"+k:100*(x[k]-base[k])})
        pairs.append(pair)
    tab(out/"pairs.csv",pairs,publish)
    classes = []
    for (name,arm,block,h), data in groups.items():
        assert len(data)==3
        old,new = np.sum(data,axis=0)
        labels = activities if name=="position" else read(out/"inputs.json")["shar"]["classes"]
        for k,label in enumerate(labels):
            n = int(old[k].sum())
            classes.append(dict(data=name,block=block,hold=h,label=k,activity=label,support_x3=n,
                                v3_hits=int(old[k,k]),v4_hits=int(new[k,k]),
                                delta_recall_pp=float(100*(new[k,k]-old[k,k])/n)))
    tab(out/"paired_classes.csv",classes,publish)
    print(len(pairs),"fits,",sum(p["updates"] for p in pairs),"updates")
    for name in paper:
        group = [p for p in pairs if p["data"]==name]
        def avg(k,seed=None):
            return float(np.mean([p[k] for p in group if seed is None or p["seed"]==seed]))
        by_seed = [avg("delta_acc",seed) for seed in (7,17,27)]
        print(name,{k:round(avg(k),5) for k in group[0] if k.startswith(("v3_","v4_","delta_"))},
              "seed deltas",by_seed,"wins",sum(p["delta_acc"]>0 for p in group),
              "consistent",min(by_seed)>0 and avg("delta_f1")>=0)


if __name__ == "__main__":
    refs = r.references()
    if "--describe" in sys.argv:
        describe(refs, True)
    else:
        publish = "--collect" in sys.argv
        check_sources(refs)
        describe(refs, publish)
        if publish:
            collect()
        verify(refs, publish)
