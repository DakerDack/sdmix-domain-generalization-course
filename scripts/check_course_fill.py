"""Verify locked training and matrix records, then write independent derived tables."""
import csv
import json
import statistics as stats
from collections import defaultdict
from pathlib import Path

from audit_course_fill import metrics, modes, out, plan, save, sha


def read(name):
    with (out/name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def audit(mode):
    gile = mode.startswith("gile_")
    lock = json.loads((out/(mode+"_lock.json")).read_bytes())
    log = out/(mode+"_training.jsonl")
    scored = out/(mode+"_scores.jsonl")
    assert lock["sha256"] == sha(log)
    trains = list(map(json.loads,log.read_bytes().splitlines()))
    scores = list(map(json.loads,scored.read_bytes().splitlines()))
    ids = [r["id"] for r in read("jobs.csv") if r["mode"]==mode]
    if gile:
        ids = [f"{mode}-{i}-{s}" for s in plan["seeds"] for i in range(4)]
    assert ids and ids==[s["id"] for s in scores]
    result = []
    for i,(r,s) in enumerate(zip(trains,scores,strict=True),1):
        t = r["trace"]
        if gile:
            j = dict(mode=r["name"],hold=r["hold"],method="GILE",seed=r["seed"],action="fit",updates=r["updates"])
            assert s["id"]==f"{mode}-{r['hold']}-{r['seed']}"
            assert len(t)==100 and r["chosen"]==max(t,key=lambda a:a[4])[0]
            cache = json.loads(Path(f"artifacts/paper_full_v2/{r['name']}.json").read_bytes())
            n = sum(z["shape"][0]//64 for z in cache["records"] if z["file"].endswith("_0.npz") and int(z["file"][0])!=r["hold"])
            assert [a[:2] for a in t]==[[e,e*n] for e in range(1,101)] and r["updates"]==100*n
            pt = Path(f".tools/course_fill/gile/{r['name']}/{r['hold']}-{r['seed']}/best.pt")
        else:
            j = r["job"]
            assert j["id"]==s["id"] and t[-1][0]==j["updates"]
            assert r["chosen"]==max(t,key=lambda a:a[2])[0]
            pt = Path(".tools/course_fill")/s["id"]/"best.pt"
            if j["action"]=="reuse":
                pt = Path(f".tools/paper_full/runs/person/budget_only/{j['hold']}/{j['seed']}/best.pt")
        assert r.get("checkpoint",r.get("sha256"))==s["sha256"]
        cm = s["cm"]
        assert [sum(a) for a in cm]==s["support"]
        assert all(len(a)==len(cm) and min(a)>=0 for a in cm)
        assert max(abs(v-s[k]) for v,k in zip(metrics(cm),("acc","f1","ba")))<1e-9
        assert all(abs(cm[k][k]/max(1,sum(a))-s["recall"][k])<1e-9 for k,a in enumerate(cm))
        prec = stats.mean(cm[k][k]/max(1,sum(a)) for k,a in enumerate(zip(*cm)))
        result.append(dict(id=s["id"],mode=j["mode"],hold=j["hold"],method=j["method"],seed=j["seed"],
                           action=j["action"],updates=j["updates"],selected=r["chosen"],seconds=r["seconds"],
                           parameters=r["parameters"],n=sum(s["support"]),acc=s["acc"],f1=s["f1"],ba=s["ba"],
                           precision=prec,zero=sum(a==0 for a in s["recall"]),absent=s["support"].count(0),
                           log=log.name+f":{i}",score=scored.name+f":{i}",sha256=s["sha256"],local=pt))
    return result


def main():
    rows = sum((audit(m) for m in plan["allowed"]+["gile_shar","gile_person","gile_pam"]),[])
    assert len(rows)==582
    assert all(sha(r["local"])==r["sha256"] for r in rows)
    by_id = {r["id"]:r for r in rows}
    direct = {(r["mode"],str(r["hold"]),r["method"],str(r["seed"])):r for r in rows if r["mode"] in modes.values()}
    matrix = []
    groups = defaultdict(list)
    for r in read("before.csv"):
        key = (modes.get(r["data"]),r["target"],r["method"],r["seed"])
        t = direct.get(key)
        assert bool(t)==(r["status"]!="HOLD")
        matrix.append(dict(**r,after="FULL_APPROX" if t else "HOLD",id=t["id"] if t else "",
                           acc_pct=100*t["acc"] if t else "",delta_pp=100*t["acc"]-float(r["paper_pct"]) if t else "",
                           train=t["log"] if t else "",score=t["score"] if t else ""))
    for r in direct.values():
        groups[r["mode"],r["method"]].append(r)
    summary = []
    for (mode,method),group in sorted(groups.items()):
        a = dict(mode=mode,method=method)
        for key in ("acc","f1","ba"):
            values = [stats.mean(100*r[key] for r in group if r["seed"]==s) for s in plan["seeds"]]
            a[key] = stats.mean(values)
            a[key+"_sd"] = stats.stdev(values)
        summary.append(a)
    figures = []
    for r in read("figures.csv"):
        k = r["panel"]
        matches = [by_id[i] for i in r["job_ids"].split("|") if i]
        key = {"Precision":"precision","Recall":"ba","F1":"f1"}.get(r["series"],"acc")
        if k in ("6a","6b","6c","7a","7b"):
            key = "matrix" if k in ("6a","6b") else "embedding"
        figures.append(dict(**r,metric=key,percent=stats.mean(100*m[key] for m in matches)
                            if matches and key in matches[0] else "",scores="|".join(m["score"] for m in matches)))
    save("individual.csv",rows)
    save("after.csv",matrix)
    save("summary.csv",summary)
    save("figure_results.csv",figures)
    print(len(rows),sum(r["updates"] for r in rows if r["action"]=="fit"),len(direct))


if __name__=="__main__":
    main()
