"""Collect or verify V7 source-only evidence. No sealed arrays required."""
import csv
import hashlib
import io
from pathlib import Path
import sys
import json
import subprocess

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.replay_v7 import v, out, work, key, records, cfg, lines, floor
from scripts.controls_replay_v7 import fingerprint, trigger
from scripts.check_replay_v5 import activities


def chronology(r):
    path = work/key(r)
    verified = v.read(path/"verified.json")
    assert verified["original"]==r["checkpoint"] and verified["trace"]==len(r["trace"])
    assert all(v.sha(path/k)==a for k,a in verified["files"].items())
    events = lines(path/"refresh.jsonl")
    steps = np.load(path/"steps.npy")
    assert steps.shape==(8016,7) and np.isfinite(steps).all()
    start = 0
    for end,loss,*_ in r["trace"]:
        assert float(steps[start:end+1,0].mean())==loss
        start = end+1
    assert [(e["step"],e["site"]) for e in events]==[
        (step,s) for step in range(0,len(steps),53) for s in r["sites"]]
    intervals = []
    for a,b in zip(events[::2],events[1::2],strict=True):
        i = a["step"]
        data = steps[i:i+53]
        total = np.linalg.norm(data[:,3:],axis=1)
        guards = [[e["site"],k,x,e["dead"][k]] for e in (a,b)
                  for k,x in enumerate(e["radius"]) if x<floor]
        intervals.append(dict(step=i,dead=sum(a["dead"])+sum(b["dead"]),shift=a["shift"],
                              guards=guards,means=data.mean(0).tolist(),
                              peak_grad=float(total.max()),peak_step=int(i+total.argmax())))
    verified.update(hold=r["hold"],seed=r["seed"],sites=r["sites"],best=r["step"],
                    intervals=intervals,first_mixed_dead=next((i for i,s in enumerate(steps) if s[2]>0),None))
    return verified


def event_table(rows):
    buf = io.StringIO()
    writer = csv.writer(buf,lineterminator="\n")
    writer.writerow(["job","step","site","class_id","activity","radius_before_floor",
                     "dead_out_of_90","after_selection"])
    for row in rows:
        for a in row["intervals"]:
            for s,k,x,n in a["guards"]:
                writer.writerow([row["job"],a["step"],s,k,activities[k],x,n,int(a["step"]>row["best"])])
    return buf.getvalue()


def matrix(rows):
    a = np.array([r["cm"] for r in rows])
    assert a.shape==(9,19,19) and (a>=0).all() and (a.sum(2)==20).all()
    return a


def evaluate(base,cur):
    def metrics(a):
        return np.array([[m["acc"],m["f1"],m["ba"],*m["recall"]]
                         for m in map(v.b.metrics,a)]).reshape(3,3,-1)*100
    t = cfg["gate"]
    orig,new = metrics(base),metrics(cur)
    d = new-orig
    changes = d[:,:,1]
    a,b = orig.mean(1)[:,3:],new.mean(1)[:,3:]
    bad = np.argwhere((a>=t["collapse_from"]) & (b<t["collapse_below"]))
    collapse = [[v.sites[i],activities[j]] for i,j in bad]
    checks = dict(f1=changes.mean()>=t["mean_f1_pp"],
        seeds=sum(changes.mean(0)>0)>=t["positive_seeds"],
        sites=sum(changes.mean(1)>0)>=t["positive_sites"],
        worst=changes.mean(1).min()>=t["min_site_pp"],
        ba=d[:,:,2].mean()>t["min_mean_ba_pp"],
        static=d[:,:,3:7].mean((0,1)).min()>=t["min_static_delta_pp"],classes=not collapse)
    return dict(mean=new.mean((0,1)).tolist(),sd=new.mean(0).std(0,ddof=1).tolist(),
                delta=d.mean((0,1)).tolist(),sd_delta=d.mean(0).std(0,ddof=1).tolist(),
                by_site=changes.mean(1).tolist(),by_seed=changes.mean(0).tolist(),
                negative=int((changes<0).sum()),collapse=collapse,
                failed=[k for k,ok in checks.items() if not ok])


def pairs():
    old = lines(v.out/"B_scores.jsonl")
    data = lines(out/"fixed.jsonl")
    for a,r in zip(old,data,strict=True):
        assert key(a)==r["job"] and a["checkpoint"]==r["checkpoint"]
        assert next(d["cm"] for d in r["sites"] if d["site"]==a["hold"])==a["cm"]
    probe = v.read(out/"probe.json")
    g = {r["job"]:r["batches"] for r in lines(out/"gradients.jsonl")}
    assert probe["trigger"]==trigger(probe["rows"][:9],g) and probe["trigger"]["eligible"]
    ce = lines(out/"ce_scores.jsonl")
    for item,r,q in zip(lines(out/"ce_training.jsonl"),old[:9],ce,strict=True):
        assert item["method"]=="bn_ce" and item["checkpoint"]==q["checkpoint"]
        assert item["freeze"]==v.sha(out/"lock.json") and item["updates"]==8016
        assert q["job"]==key(r) and (item["hold"],item["seed"])==(r["hold"],r["seed"])
        assert item["step"]==max(item["trace"],key=lambda x:x[2])[0]
    shift = probe["rows"][9:]
    assert [a["job"] for a in shift]==[key(r) for r in old[18:]]
    groups = dict(bn=matrix(old[:9]),all=matrix(old[9:18]),late=matrix(old[18:]),
                  late_zero_beta2=matrix(shift),bn_ce=matrix(ce))
    results = {k:evaluate(groups["bn"],a) for k,a in groups.items()}
    z = results["late_zero_beta2"]
    if z["mean"][1]<=results["late"]["mean"][1]:
        z["failed"].append("late_f1")
    buf = io.StringIO()
    writer = csv.writer(buf,lineterminator="\n")
    writer.writerow(["model","site","seed","accuracy","f1","ba","delta_f1_pp",*activities])
    for name,arr in groups.items():
        for r,cm,a in zip(old[:9],arr,groups["bn"],strict=True):
            m = v.b.metrics(cm)
            vals = [m["acc"],m["f1"],m["ba"],m["f1"]-v.b.metrics(a)["f1"],*m["recall"]]
            writer.writerow([name,r["hold"],r["seed"],*[round(100*z,6) for z in vals]])
    return results,buf.getvalue()


def sensitivity():
    # Descriptive stricter checks, separate from the frozen pooled gate.
    a,b = [matrix(rows).reshape(3,3,19,19).diagonal(axis1=2,axis2=3)*5 for rows in
           (lines(v.out/"B_scores.jsonl")[:9],lines(out/"ce_scores.jsonl"))]
    single = [[v.sites[i],v.seeds[j],activities[k],int(a[i,j,k])]
              for i,j,k in np.argwhere((a>=10)&(b==0))]
    weak = [[v.sites[i],activities[k],float(a[i,:,k].mean())]
            for i,k in np.argwhere((a.sum(1)>0)&(b.sum(1)==0))]
    return dict(single_to_zero=single,any_positive_site_to_zero=weak,
                zero_classes=[activities[k] for k in np.flatnonzero(b.sum((0,1))==0)])


def author():
    d = v.read(out/"sources.json")[2]["paths"]
    files = {}
    for path,remote in d.items():
        if path.startswith("sdmix/") and path.endswith(".py"):
            p = Path("original/robustlearn")/path
            oid = subprocess.check_output(["git","hash-object","--no-filters",str(p)],text=True).strip()
            assert oid==remote
            files[path] = dict(blob=oid,sha256=v.sha(p))
    assert len(files)==16
    return files


def development_hashes():
    hashes = {}
    for site in v.sites:
        for split in ("train","select","validate"):
            x,y = v.t.source(site,split)
            hashes[f"{site}_{split}"] = [hashlib.sha256(a.numpy().tobytes()).hexdigest()
                                         for a in (x,y)]
    return hashes


if __name__=="__main__":
    assert fingerprint()==v.read(out/"lock.json")
    refs = [r for r in records() if r["guards"]]
    if "--collect" in sys.argv:
        v.save(out/"author.json",author())
        with (out/"timeline.jsonl").open("x",newline="\n") as f:
            for r in refs:
                print(json.dumps(chronology(r),separators=(",",":"),allow_nan=False),file=f)
    timeline = lines(out/"timeline.jsonl")
    if "--events" in sys.argv:
        with (out/"floor_events.csv").open("x",newline="") as f:
            f.write(event_table(timeline))
    assert event_table(timeline)==(out/"floor_events.csv").read_text()
    for row,r in zip(timeline,refs,strict=True):
        assert row["job"]==key(r) and row["original"]==r["checkpoint"]
        assert sum(len(a["guards"]) for a in row["intervals"])==r["guards"]
        if "--local" in sys.argv:
            assert row==chronology(r)
    if "--timeline" in sys.argv:
        print("matched",len(refs),sum(r["guards"] for r in refs))
        sys.exit()
    metrics,csv_data = pairs()
    if "--save" in sys.argv:
        v.save(out/"summary.json",metrics)
        with (out/"pairs.csv").open("x",newline="") as f:
            f.write(csv_data)
    if "--sensitivity" in sys.argv:
        v.save(out/"sensitivity.json",sensitivity())
    assert v.read(out/"sensitivity.json")==sensitivity()
    assert v.read(out/"summary.json")==metrics and (out/"pairs.csv").read_text()==csv_data
    if "--local" in sys.argv:
        if "--hash-inputs" in sys.argv:
            v.save(out/"development.json",development_hashes())
        assert development_hashes()==v.read(out/"development.json")
        assert author()==v.read(out/"author.json")
        for r in lines(out/"ce_training.jsonl"):
            folder = work/("ce_bn_%d_%d"%(r["hold"],r["seed"]))
            assert v.sha(folder/"best.pt")==r["checkpoint"]
            assert r.pop("stdout")==(work/(folder.name+".log")).read_text().splitlines()
            assert r==v.read(folder/"result.json")
    for k,m in metrics.items():
        print(k,np.round(m["mean"][:7],3),np.round(m["by_site"],3),
              np.round(m["by_seed"],3),m["failed"],m["collapse"])
