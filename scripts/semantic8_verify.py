"""Offline verification of the six figure rows, including per-run selection and counts."""
import json
import math
from pathlib import Path
from statistics import mean, stdev

base = Path("artifacts/semantic8")


def supplement(figures, sha, check_matrix, private=False):
    plan = json.loads((base/"plan.json").read_bytes())
    lock = json.loads((base/"lock.json").read_bytes())
    scoring = json.loads((base/"score_lock.json").read_bytes())
    assert sha(base/"plan.json")==lock["plan"] and sha(base/"lock.json")==scoring["lock"]
    assert sha(base/"training.jsonl")==lock["training"]
    for path,h in {**plan["inputs"],**scoring["scripts"]}.items():
        assert sha(base/"before.csv" if path=="artifacts/course_final/figures.csv" else Path(path))==h
    raw = json.loads(Path("artifacts/usc68/plan.json").read_bytes())
    expected = [dict(j,method="Semantic",id=j["id"].replace("SDMix","Semantic"))
                for j in raw["jobs"] if j["method"]=="SDMix"]
    assert plan["jobs"]==expected and len(expected)==len(lock["weights"])==24
    assert len(list((base/"scores").glob("*.json")))==24
    rows = list(map(json.loads,(base/"training.jsonl").read_bytes().splitlines()))
    refs = {r["job"]["id"]:r for r in map(json.loads,Path("artifacts/usc68/training.jsonl").read_bytes().splitlines())}
    index = {}
    pairs = []
    for i,(j,r) in enumerate(zip(expected,rows,strict=True),1):
        name = j["id"]
        path = base/"scores"/(name+".json")
        s = json.loads(path.read_bytes())
        assert name not in index and j==r["job"]==s["job"] and r["signature"]==lock["plan"]
        assert s["sha256"]==r["sha256"]==lock["weights"][name]
        if private:
            assert sha(Path(".tools/semantic8")/name/"best.pt")==s["sha256"]
        trace = r["trace"]
        assert [a[0] for a in trace]==list(range(100,j["updates"],100))+[j["updates"]]
        assert all(len(a[3])==3 and abs(mean(a[3])-a[1])<1e-10 and math.isfinite(a[2][0])
                   and all(0<=v<=1 for v in a[3]) for a in trace)
        assert s["chosen"]==r["chosen"]==max(trace,key=lambda x:x[1])[0]
        check_matrix(s,raw["files"])
        index[name] = s
        values = {}
        for m in ["DeepAll","Mixup","SDMix"]:
            key = name.replace("Semantic",m)
            ref = refs[key]
            assert ref["job"]==dict(j,id=key,method=m) and ref["parameters"]==r["parameters"]
            values[m] = json.loads((Path("artifacts/usc68/scores")/(key+".json")).read_bytes())["acc"]*100
        acc = s["acc"]*100
        pairs.append(dict(panel="8d" if j["table"]==4 else "8e",hold=j["hold"],seed=j["seed"],id=name,
            updates=j["updates"],chosen=r["chosen"],source_acc=max(x[1] for x in trace)*100,
            **values,Semantic=acc,f1=s["f1"]*100,ba=s["ba"]*100,zero=s["recall"].count(0),
            semantic_minus_mixup=acc-values["Mixup"],sdmix_minus_semantic=values["SDMix"]-acc,
            train=f"artifacts/semantic8/training.jsonl:{i}",score=path.as_posix(),sha256=r["sha256"]))
    assert sum(p["updates"] for p in pairs)==655182
    missing = [r for r in figures if not r["job_ids"]]
    assert len(missing)==6
    for r in missing:
        assert r["panel"] in ("8d","8e") and r["setting"]=="Semantic" and "NOT_RUN" in r["gap"]
        ids = [f"t{4 if r['panel']=='8d' else 5}-{i}-Semantic-{r['seed']}" for i in range(4)]
        r.update(job_ids="|".join(ids),scores="|".join(f"artifacts/semantic8/scores/{k}.json" for k in ids),
                 gap="reconstructed, source-selected CE",percent=mean(index[k]["acc"]*100 for k in ids))
    assert len(figures)==378 and all(r["job_ids"] and r["scores"] for r in figures)
    assert sum(r["percent"]!="" for r in figures)==369
    summary = []
    for panel in ["8d","8e"]:
        for method in ["DeepAll","Mixup","Semantic","SDMix"]:
            group = [r for r in figures if r["panel"]==panel and r["setting"]==method]
            assert [int(r["seed"]) for r in group]==[7,17,27]
            points = [float(r["percent"]) for r in group]
            for seed,point in zip((7,17,27),points):
                block = [r for r in pairs if r["panel"]==panel and r["seed"]==seed]
                assert {r["hold"] for r in block}==set(range(4))
                assert abs(mean(r[method] for r in block)-point)<1e-10
            summary.append(dict(panel=panel,method=method,paper_approx=group[0]["approximate_pct"],
                seed7=points[0],seed17=points[1],seed27=points[2],accuracy=mean(points),sd=stdev(points)))
    return pairs,summary
