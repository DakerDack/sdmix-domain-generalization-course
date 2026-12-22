"""Assemble the 75 frozen runs. Run with --collect on the training host or verify the public evidence without it."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import statistics as stats

import numpy as np

root = Path(".tools/paper_full")
out = Path("artifacts/paper_full_v2")
docs = Path("docs/paper_reproduction")
cfg = Path("configs/paper_full_v2.json")
code = Path("src/full_v2.py")
plan = json.loads(cfg.read_text())
schemes = {"person":"DSADS","shar":"SHAR","pam":"PAMAP2","position":"DSADS_position"}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def store(name, data):
    (out/name).write_text(json.dumps(data,allow_nan=False,separators=(",",":"))+"\n",encoding="utf8")


def tab(p, rows, publish):
    f = io.StringIO()
    wr = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
    wr.writeheader()
    for row in rows:
        wr.writerow({k:round(float(x),6) if isinstance(x,float) else x for k,x in row.items()})
    if publish:
        p.write_bytes(f.getvalue().encode("utf8"))
    elif p.read_text(encoding="utf8") != f.getvalue():
        raise ValueError(f"Summary differs from archived runs: {p}")


def expected():
    for name,n in plan["datasets"].items():
        for recipe in (plan["person_recipes"] if name=="person" else ["ported"]):
            for h in range(n):
                for seed in plan["seeds"]:
                    yield name,recipe,h,seed


def collect():
    import torch
    assert not list((root/"runs").rglob("failure.txt"))
    payload = []
    for name,recipe,h,seed in expected():
        key = "_".join(map(str,[name,recipe,h,seed]))
        p = root/"runs"/name/recipe/str(h)/str(seed)
        r = read(p/"result.json")
        assert read(p/"origin.json") == r["meta"]
        assert sha(p/"best.pt")==r["checkpoint"]
        saved = torch.load(p/"best.pt",map_location="cpu",weights_only=True)
        assert saved["step"] == r["result"]["chosen"]
        assert all(torch.isfinite(t).all() for t in saved["weights"].values())
        assert (saved["sigma"]>0).all() and torch.isfinite(saved["mu"]).all()
        if recipe=="author_raw":
            assert (saved["mu"]==0).all() and (saved["sigma"]==1).all()
        r["stdout"] = (root/"runs"/(key+".log")).read_text().splitlines()
        payload.append(r)
    out.mkdir(exist_ok=True)
    for name in schemes:
        (out/(name+".json")).write_bytes((root/name/"index.json").read_bytes())
    for name in ("source","audit"):
        store(name+".json",read(root/(name+".json")))
    store("smoke.json",[read(p) for p in sorted((root/"smoke").rglob("result.json"))])
    store("runs.json",payload)
    paused = root/"paused_position_4_27"
    if paused.exists():
        store("paused.json",dict(status="USER_PAUSED_NO_SCORE",meta=read(paused/"27/origin.json"),
                                 trace=read(paused/"27/progress.json"),checkpoint=sha(paused/"27/best.pt"),
                                 stdout=(paused/"position_ported_4_27.log").read_text().splitlines()))


def historical(publish):
    a = Path("artifacts/performance_recovery/A_formal_v1")
    runs = [read(p) for p in sorted(a.glob("env*/A/*/sdmix/*/result.json"))]
    assert len(runs)==12 and all(r["updates"]==8551 for r in runs)
    trend = []
    for last in (100,500,1000,2000,4000,8550):
        for r in runs:
            best = max((t for t in r["history"] if t["step"]<=last),key=lambda t:t["valid"])
            if last==8550:
                assert best==r["best"]
            trend.append(dict(hold=r["env"],seed=r["seed"],budget=last+1,
                              selected_updates=best["step"]+1,
                              **{k:best[k]*100 for k in ("train","valid","target")}))
    tab(out/"historical.csv",trend,publish)
    return {(r["env"],r["seed"]):r for r in runs}


def paired(rows,publish):
    person = {(r["recipe"],r["hold"],r["seed"]):r for r in rows if r["data"]=="person"}
    diffs = []
    for h in range(4):
        for seed in plan["seeds"]:
            b,raw,z = [person[k,h,seed] for k in ("budget_only","author_raw","author_z")]
            diffs.append(dict(hold=h,seed=seed,more_updates=b["change"],source_scaling=z["acc"]-raw["acc"],
                              recipe_and_split=z["acc"]-b["acc"],raw_vs_historical=raw["acc"]-raw["historical"],
                              scaling_valid=z["valid"]-raw["valid"],scaling_f1=z["macro_f1"]-raw["macro_f1"]))
    tab(out/"paired.csv",diffs,publish)


def verify(publish=False):
    tables = list(csv.DictReader((docs/"comparison.csv").open(encoding="utf-8-sig")))
    paper = {(r["data"],r["target"]):float(r["paper_acc_pct"]) for r in tables if r["method"]=="SDMix"}
    history = historical(publish)
    old = {(n,r["target"],r["seed"]):r for n in schemes
           for r in read(Path("artifacts/paper_v1")/(n+".json"))["records"] if r["method"]=="SDMix"}
    runs = read(out/"runs.json")
    smokes = read(out/"smoke.json")
    assert len(runs)==len(list(expected()))==75 and len(smokes)==6
    assert all(x["meta"]["smoke"] and x["result"]["updates"]==2 for x in smokes)
    assert len({x["meta"]["commit"] for x in runs})==1
    if (out/"paused.json").exists():
        paused = read(out/"paused.json")
        replay, = [x for x in runs if x["meta"]==paused["meta"]]
        assert paused["trace"][-1][0]==15000
        assert paused["trace"]==replay["result"]["trace"][:len(paused["trace"])]
        print("paused run matched",len(paused["trace"]),"validation checks")
    rows = []
    classes = []
    for item,(n,recipe,h,s) in zip(runs,expected()):
        m,r = item["meta"],item["result"]
        assert (m["name"],m["recipe"],m["hold"],m["seed"])==(n,recipe,h,s)
        assert not m["smoke"] and m["code"]==sha(code) and m["config"]==sha(cfg)
        manifest = out/(n+".json")
        assert sha(manifest)==m["manifest"]
        info = read(manifest)["records"]
        cm = np.asarray(r["confusion"])
        counts = info[h*3+2]["counts"]
        # np.bincount without minlength omits trailing classes absent in the holdout.
        assert np.array_equal(cm.sum(1), counts+[0]*(len(cm)-len(counts)))
        assert (cm>=0).all() and cm.shape[0]==cm.shape[1]
        tp = np.diag(cm)
        recall = tp/np.maximum(cm.sum(1),1)
        f1 = (2*tp/np.maximum(cm.sum(0)+cm.sum(1),1)).mean()
        assert np.allclose([r["acc"],r["ba"],r["f1"]],[tp.sum()/cm.sum(),recall.mean(),f1])
        assert np.allclose(r["recall"],recall)
        for k,row in enumerate(cm):
            others = row.copy()
            others[k] = 0
            classes.append(dict(data=n,recipe=recipe,hold=h,seed=s,category=k,
                                support=int(row.sum()),correct=int(tp[k]),recall=100*float(recall[k]) if row.sum() else "",
                                most_frequent_error=int(others.argmax()) if others.max() else "",
                                error_count=int(others.max())))
        previous = old[n,h,s]
        budget = recipe=="budget_only"
        sizes = [a["shape"][0] for i,a in enumerate(info) if i%3==0 and i//3!=h]
        total = min(sizes)*150//32+1
        assert r["updates"]==total
        if budget:
            assert previous["params"]==r["params"]
            diff = float(abs(np.subtract(previous["trace"],r["trace"][:5])).max())
            assert diff==r["prefix_max_diff"]
        else:
            assert r["train_sizes"]==sizes and r["radius_period"]==min(sizes)//32
            assert r["valid_sizes"]==[a["shape"][0] for i,a in enumerate(info) if i%3==1 and i//3!=h]
            assert all(abs(np.mean(t[3])-t[2])<1e-10 for t in r["trace"])
            assert r["params"]==(read(Path(plan["author_plan"]))["A"]["task_parameters"][h]
                                 if n=="person" else plan["ported"])
        trace = r["trace"]
        steps = list(range(20,total+1,20)) if budget else list(range(0,total,100))
        if steps[-1] != total-int(not budget):
            steps.append(total-int(not budget))
        assert [t[0] for t in trace]==steps
        assert all(np.isfinite(t[1]) and 0<=t[2]<=1 for t in trace)
        best = max(trace,key=lambda t:t[2])
        assert best[0]==r["chosen"]
        acc = 100*r["acc"]
        ref = paper[schemes[n],str(h)]
        rows.append(dict(data=n,recipe=recipe,hold=h,seed=s,updates=total,
                         chosen_updates=best[0]+int(not budget),valid=100*best[2],
                         acc=acc,ba=100*r["ba"],macro_f1=100*r["f1"],
                         supported_ba=100*float(recall[cm.sum(1)>0].mean()),
                         absent=int((cm.sum(1)==0).sum()),zero_recall=int(((recall==0)&(cm.sum(1)>0)).sum()),
                         old_acc=100*previous["acc"],change=acc-100*previous["acc"],
                         paper=ref,gap=acc-ref,historical=100*history[h,s]["best"]["target"] if n=="person" else "",
                         prefix_diff=r.get("prefix_max_diff",""),seconds=r["seconds"],checkpoint=item["checkpoint"]))
    tab(out/"individual.csv",rows,publish)
    tab(out/"classes.csv",classes,publish)
    paired(rows,publish)
    summary = []
    for n,recipe in dict.fromkeys((r["data"],r["recipe"]) for r in rows):
        for h in [*range(plan["datasets"][n]),"-"]:
            group = [r for r in rows if r["data"]==n and r["recipe"]==recipe and h in ("-",r["hold"])]
            avg = {k:stats.mean(r[k] for r in group)
                   for k in ["acc","ba","supported_ba","macro_f1","valid","old_acc","change","absent","zero_recall"]}
            ref = paper[schemes[n],str(h)]
            seed_acc = [stats.mean(r["acc"] for r in group if r["seed"]==s) for s in plan["seeds"]]
            summary.append(dict(data=n,recipe=recipe,hold=h,runs=len(group),**avg,
                                seed_sd=stats.stdev(seed_acc),paper=ref,gap=avg["acc"]-ref,
                                **dict(zip(["seed7","seed17","seed27"],seed_acc))))
    tab(docs/"full_v2.csv",summary,publish)
    print("runs",len(rows),"updates",sum(r["updates"] for r in rows),
          "seconds",sum(r["seconds"] for r in rows),"commits",set(r["meta"]["commit"] for r in runs))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect",action="store_true")
    publish = parser.parse_args().collect
    if publish:
        collect()
    verify(publish)
