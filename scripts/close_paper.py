"""Audit local checkpoints and export portable per-seed evidence."""
import csv
import json
import hashlib
from pathlib import Path
import sys
import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support
sys.path.insert(0, str(Path.cwd()))
from src.paper_v1 import jobs,metric,sha,c,work,config

out = Path("artifacts/paper_v1")
out.mkdir(exist_ok=True)
doc = Path("docs/paper_reproduction")
def save(name,rows):
    with (doc/name).open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def validate(r):
    a=np.array(r["confusion"])
    assert a.sum()==r["support"][-1] and a.min()>=0
    i,j=np.indices(a.shape)
    y=np.repeat(i.flatten(),a.flatten())
    pred=np.repeat(j.flatten(),a.flatten())
    _,rec,f,_=precision_recall_fscore_support(y,pred,labels=np.arange(len(a)),zero_division=0)
    np.testing.assert_allclose(rec,r["recall"])
    np.testing.assert_allclose([f.mean(),rec.mean(),np.mean(y==pred)],[r[k] for k in ["f1","ba","acc"]])
    assert r["chosen"]==max(r["trace"],key=lambda t:t[2])[0]


def archive(mode):
    base=work/(mode+"_full")
    info=json.loads((base/"origin.json").read_text())
    assert info["config"]==sha(config) and info["code"]==sha(Path("src/paper_v1.py"))
    records=[]
    for j,(t,m,s,p) in enumerate(jobs(mode)):
        r=json.loads((base/f"{j}.json").read_text())
        assert [r[q] for q in ["target","method","seed","params"]]==[t,m,s,p]
        assert len(r["trace"])==5 and sha(base/f"{j}.pt")==r["sha256"]
        ck=torch.load(base/f"{j}.pt",map_location="cpu",weights_only=True)
        assert ck["step"]==r["chosen"] and all(torch.isfinite(v).all() for v in ck["weights"].values())
        validate(r)
        records.append(r)
    (out/(mode+".json")).write_text(json.dumps(dict(meta=info,records=records),indent=1),encoding="utf8")
    print(mode,len(records),round(sum(r["seconds"] for r in records),2))
    return records


def group(records):
    groups={}
    for mode,items in records.items():
        for r in items:
            p=r["params"]
            key=(mode,r["target"],r["method"],p.get("segments",""),p["alpha"],p["gamma"],p["top"],p["radius"])
            groups.setdefault(key,[]).append(r)
    table=[]
    for key,b in groups.items():
        assert [r["seed"] for r in b]==c["seeds"]
        row=dict(zip("mode target method segments alpha gamma top radius".split(),key))
        row.update(n_train=b[0]["support"][0],n_val=b[0]["support"][1],n_test=b[0]["support"][2],params=b[0]["parameters"])
        for k in ("acc","ba","f1","seconds","recall"):
            values=np.array([r[k] for r in b])*(1 if k=="seconds" else 100)
            for suffix,f in [("",np.mean),("_sd",lambda v,axis:v.std(axis=axis,ddof=1))]:
                row[k+suffix]=np.round(f(values,axis=0),4).tolist()
        table.append(row)
    return table


def compare(t):
    primary=list(csv.DictReader((doc/"matrix.csv").open(encoding="utf8")))
    for r in primary:
        if r["data"]=="SHAR":
            r["limitation"]="IDs resolved via GILE; trial split and channel order not confirmed by SDMix"
        mode={"SHAR":"shar","DSADS":"person","DSADS_position":"position","PAMAP2":"pam"}.get(r["data"])
        b=[q["acc"] for q in t if mode==q["mode"] and q["method"]==r["method"]
           and r["target"] in ["-",str(q["target"])]]
        r["v1_mode"]=mode or ""
        r["v1_status"]="APPROX" if b else "NOT_RUN"
        r["v1_acc"]=round(float(np.mean(b)),4) if b else ""
        r["v1_gap_pp"]=round(r["v1_acc"]-float(r["paper_acc_pct"]),4) if b else ""
    assert sum(bool(r["v1_acc"]!="") and r["target"]!="-" for r in primary)==136
    save("comparison.csv",primary)


def gate(records):
    gates=[]
    for t in range(5):
        scores={}
        for r in records["position"]+records["extension"]:
            if r["target"]==t:
                scores.setdefault(r["method"],[]).append(r["f1"])
        ref=max(["DeepAll","Mixup","SDMix"],key=lambda m:np.mean(scores[m]))
        delta=100*(np.array(scores["paired"])-scores[ref])
        contrast=100*np.mean(np.subtract(scores["paired"],scores["unpaired"]))
        floor=100*np.mean([r["recall"] for r in records["extension"] if r["target"]==t and r["method"]=="paired"],axis=0).min()
        wins=int(sum(delta>0))
        gates.append(dict(target=t,ref=ref,gain_pp=delta.mean(),wins=wins,paired_minus_shuffle=contrast,
                          minimum_recall=floor,passed=bool(delta.mean()>=2 and wins>=2 and contrast>0 and floor>0)))
    save("gate.csv",gates)


def historical():
    rows=[]
    for m in ["erm","mixup","sdmix"]:
        for seed in c["seeds"]:
            f=Path(f"artifacts/performance_recovery/A_formal_v1/env0/A/0/{m}/{seed}/result.json")
            cm=np.array(json.loads(f.read_text())["target"]["confusion"])
            assert cm.shape==(19,19) and (cm.sum(1)==120).all()
            p=np.diag(cm)/np.maximum(1,cm.sum(0))
            rows.append(dict(method=m,seed=seed,precision=p.mean(),recall=metric(cm)["ba"],
                             macro_f1=metric(cm)["f1"],walk8_to_9=cm[8,9],stand1_to_6=cm[1,6],file=f.as_posix()))
    save("figure5a_6.csv",rows)


if __name__=="__main__":
    historical()
    records={m:archive(m) for m in ("position","person","shar","pam","iid","scan","extension")}
    t=group(records)
    save("results.csv",t)
    compare(t)
    gate(records)
