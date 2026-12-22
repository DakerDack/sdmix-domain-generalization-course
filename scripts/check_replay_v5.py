"""Recompute all source diagnostics from small public records. No signal files required."""
import csv
from copy import deepcopy
import io
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src import bn_v5 as b, replay_v5 as t

out = t.public
names = ("acc","f1","ba")
activities = ("sitting standing lying_back lying_right upstairs downstairs elevator_still "
              "elevator_moving parking_walk treadmill_flat treadmill_incline treadmill_run stepper "
              "cross_trainer cycling_horizontal cycling_vertical rowing jumping basketball").split()


def table(name,rows,save):
    f = io.StringIO()
    w = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
    w.writeheader()
    for row in rows:
        w.writerow({k:round(float(x),6) if isinstance(x,(float,np.floating)) else x for k,x in row.items()})
    path = out/(name+".csv")
    if save:
        path.write_bytes(f.getvalue().encode())
    else:
        assert path.read_text()==f.getvalue(),path


def read(name):
    return json.loads((out/name).read_text())


def verify_training(rows):
    t.check_split()
    assert read("freeze.json")["files"]==t.fingerprints()
    lock = read("locked.json")
    assert lock["training"]==t.sha(out/"training.jsonl") and lock["freeze"]==t.sha(out/"freeze.json")
    assert lock["code"]==t.sha(Path(b.__file__))
    logs = list(map(json.loads,(out/"training.jsonl").read_text().splitlines()))
    smoke = read("smoke.json")
    assert smoke["smoke"] and smoke["updates"]==2 and smoke["trace"][0]==logs[0]["trace"][0]
    for job,log,row in zip(t.jobs,logs,rows,strict=True):
        assert job==(log["hold"],log["seed"])==tuple(row["job"])
        assert log["sites"]==[i for i in t.c["sites"] if i!=job[0]]
        assert log["checkpoint"]==row["checkpoint"] and log["freeze"]==lock["freeze"]
        assert not log["smoke"] and log["sizes"]==[1710,1710] and log["parameters"]==216499
        assert log["updates"]==8016 and log["period"]==53
        assert [x[0] for x in log["trace"]]==list(range(0,8016,100))+[8015]
        for step,loss,score,vals in log["trace"]:
            assert np.isfinite(loss) and len(vals)==2 and abs(score-np.mean(vals))<1e-12
            assert all(0<=x<=1 for x in vals)
        best = max(log["trace"],key=lambda x:x[2])
        assert (log["step"],log["best"])==(best[0],best[2])
        assert row["batch_invariant"] and row["mode_equal"] and len(row["buffers"])==64
    print(len(logs),"fits",sum(x["updates"] for x in logs),"updates")


@torch.no_grad()
def replay_buffers():
    """Reopen saved buffers, never re-estimate them on the validation split."""
    t.setup()
    for line in (out/"diagnosis.jsonl").read_text().splitlines():
        row = json.loads(line)
        job = tuple(row["job"])
        training,net = b.load(job)
        path = t.work/"runs"/("%d_%d"%job)/"buffers.pt"
        assert t.sha(path)==row["buffers"]
        saved = torch.load(path,map_location="cpu",weights_only=True)
        x,y = t.source(job[0],"validate")
        for method in t.c["methods"]:
            models = []
            for buffers in saved[method]:
                m = deepcopy(net)
                for layer,(mu,var) in zip(b.layers(m),buffers,strict=True):
                    layer.running_mean.copy_(mu)
                    layer.running_var.copy_(var)
                models.append(m)
            assert b.cm(y,b.predict(models,x,1))==row["fixed"][method]["unseen"]
        scores = []
        for site in training["sites"]:
            a,z = t.source(site,"select")
            scores.append(float((b.predict([net],a)==z).sum())/len(z))
        assert abs(np.mean(scores)-training["best"])<1e-12
    print("Restored 9 checkpoints, matched all 27 unseen-source matrices with batch size 1")


def score(matrix,count):
    cm = np.array(matrix)
    assert cm.shape==(19,19) and cm.dtype.kind=="i" and cm.min()>=0 and (cm.sum(1)==count).all()
    m = b.metrics(cm)
    assert np.isclose(m["acc"],m["ba"])
    return {k:100*m[k] for k in names}


def summarize(rows,save):
    pairs,classes,summary = [],[],[]
    for role in ("known","unseen"):
        for method in t.c["methods"]:
            group = []
            for row in rows:
                h,s = row["job"]
                matrix = row["fixed"][method][role]
                n = 40 if role=="known" else 20
                values = score(matrix,n)
                base = score(row["fixed"]["original"][role],n)
                info = dict(role=role,method=method,hold=h,seed=s)
                group.append(dict(**info,**values,**{"delta_"+k:values[k]-base[k] for k in names}))
                for k,a in enumerate(activities):
                    classes.append(dict(**info,label=k,activity=a,n=n,hits=matrix[k][k],
                                        recall=100*matrix[k][k]/n))
            pairs.extend(group)
            for hold in [*t.c["sites"],"mean"]:
                data = [x for x in group if hold=="mean" or x["hold"]==hold]
                stats = dict(role=role,method=method,hold=hold)
                for k in (*names,*("delta_"+m for m in names)):
                    vals = [np.mean([x[k] for x in data if x["seed"]==s]) for s in t.c["seeds"]]
                    stats[k] = np.mean(vals)
                    stats[k+"_sd"] = np.std(vals,ddof=1)
                stats["negative_f1_pairs"] = sum(x["delta_f1"]<0 for x in data)
                stats["negative_acc_pairs"] = sum(x["delta_acc"]<0 for x in data)
                summary.append(stats)
    for name,data in [("pairs",pairs),("classes",classes),("summary",summary)]:
        table(name,data,save)


def diagnosis(rows,save):
    probes,stats = [],[]
    for row in rows:
        h,s = row["job"]
        assert len(row["probe"])==24
        for x in row["probe"]:
            values = score(x["cm"],40 if x["role"]=="known" else 20)
            probes.append(dict(hold=h,seed=s,role=x["role"],size=x["size"],ratio=x["ratio"],
                               order=x["order"],**values))
        for i,d in enumerate(row["stats"]):
            mu,var = np.asarray(d["means"]),np.asarray(d["variances"])
            assert mu.shape==var.shape==(2,[16,32,256][i]) and (var>=0).all()
            sd = np.sqrt(np.asarray(d["running_var"])+1e-5)
            shifts = (mu-np.asarray(d["running_mean"]))/sd
            gap = np.sqrt(np.mean((shifts[0]-shifts[1])**2))
            assert np.isclose(gap,d["site_gap_rms"])
            for j,site in enumerate(a for a in t.c["sites"] if a!=h):
                logratio = np.mean(np.abs(np.log2((var[j]+1e-5)/sd**2)))
                shift = np.sqrt(np.mean(shifts[j]**2))
                assert np.isclose(shift,d["mean_shift_rms"][j]) and np.isclose(logratio,d["log2_var_abs"][j])
                stats.append(dict(hold=h,seed=s,layer=i,site=site,site_gap_rms=gap,
                                  mean_shift_rms=shift,mean_abs_log2_var_ratio=logratio))
    table("probes",probes,save)
    table("moments",stats,save)


def verify(save=False):
    rows = list(map(json.loads,(out/"diagnosis.jsonl").read_text().splitlines()))
    verify_training(rows)
    decision = b.gate(rows)
    assert decision==read("gate.json")
    summarize(rows,save)
    diagnosis(rows,save)
    print(decision)


if __name__=="__main__":
    verify("--collect" in sys.argv)
    if "--local" in sys.argv:
        replay_buffers()
