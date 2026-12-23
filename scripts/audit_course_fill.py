"""Index historical evidence and derive a finite queue. No training or test inputs."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

out = Path("artifacts/course_fill")
paper = Path("docs/paper_reproduction")
plan = json.loads(Path("configs/course_fill.json").read_bytes())
modes = dict(SHAR="shar", DSADS="person", PAMAP2="pam", DSADS_position="position")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(name, rows):
    out.mkdir(exist_ok=True)
    with (out / name).open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def metrics(cm):
    n = len(cm)
    a = [sum(row) for row in cm]
    b = [sum(row) for row in zip(*cm)]
    tp = [cm[i][i] for i in range(n)]
    return [sum(tp)/sum(a), sum(2*x/max(1,y+z) for x,y,z in zip(tp,a,b))/n,
            sum(x/max(1,y) for x,y in zip(tp,a))/n]


def history():
    rows = []
    def log(stage, mode, hold, method, seed, updates, file, ck, cm, recipe, raw=None):
        scores = metrics(cm) if cm else [""]*3
        if raw:
            assert max(abs(s-raw[k]) for s,k in zip(scores, ("acc","f1","ba"))) < 1e-9
        rows.append(dict(stage=stage, mode=mode, hold=hold, method=method, seed=seed,
                         recipe=recipe, updates=updates, acc=scores[0], f1=scores[1], ba=scores[2],
                         log=file, checkpoint=ck))
    for p in sorted(Path("artifacts/performance_recovery/A_formal_v1").glob("env*/A/*/*/*/result.json")):
        r = json.loads(p.read_bytes())
        assert r["updates"] == 8551 and not r["smoke"] and r["status"] == "PASS"
        assert r["best"]["step"] == max(r["history"],key=lambda t:t["valid"])["step"]
        log("A","person",r["env"],dict(erm="DeepAll",mixup="Mixup",sdmix="SDMix")[r["method"]],
            r["seed"],8551,p.as_posix(),r["checkpoint_sha256"],r["target"]["confusion"],"author")
    assert len(rows) == 36
    for mode in plan["allowed"]+["extension"]:
        file = "artifacts/paper_v1/"+mode+".json"
        data = json.loads(Path(file).read_bytes())
        assert data["meta"]["config"] == sha(Path(plan["models"]))
        assert data["meta"]["code"] == sha(Path("src/paper_v1.py"))
        for j,r in enumerate(data["records"]):
            assert r["trace"][-1][0] == 100
            assert sha(Path(f".tools/final9/{mode}_full/{j}.pt")) == r["sha256"]
            log("V1",mode,r["target"],r["method"],r["seed"],100,file+f"#records[{j}]",
                r["sha256"],r["confusion"],json.dumps(r["params"],sort_keys=True),r)
    file = "artifacts/paper_full_v2/runs.json"
    for j,d in enumerate(json.loads(Path(file).read_bytes())):
        m,r = d["meta"],d["result"]
        assert not m["smoke"]
        if m["recipe"]=="budget_only":
            assert r["updates"]==8551 and r["chosen"]==max(r["trace"],key=lambda a:a[2])[0]
            assert sha(Path(f".tools/paper_full/runs/person/budget_only/{m['hold']}/{m['seed']}/best.pt"))==d["checkpoint"]
        log("V2",m["name"],m["hold"],"SDMix",m["seed"],r["updates"],file+f"#[{j}]",
            d["checkpoint"],r["confusion"],m["recipe"],r)
    for stage,folder in [("V3","paper_replay_v3"),("V4","radius_v4")]:
        file = f"artifacts/{folder}/runs.jsonl"
        for j,line in enumerate(Path(file).read_bytes().splitlines(),1):
            r = json.loads(line)
            name,recipe,k,h,s = r["meta"]["job"]
            log(stage,name,h,"SDMix",s,r["updates"],file+f":{j}",r["checkpoint"],
                r.get("confusion"),recipe+f"/{k}",r if "confusion" in r else None)
    for stage,sub in [("V5","replay_v5/"),("V6A","replay_v6/A_"),("V6B","replay_v6/B_"),("V7","replay_v7/ce_")]:
        file = "artifacts/"+sub+"training.jsonl"
        scores = "artifacts/"+("replay_v6/B_" if stage=="V5" else sub)+"scores.jsonl"
        by_ck = {r["checkpoint"]:(i,r["cm"]) for i,r in enumerate(map(json.loads,Path(scores).read_bytes().splitlines()),1)}
        for j,r in enumerate(map(json.loads,Path(file).read_bytes().splitlines()),1):
            i,cm = by_ck[r["checkpoint"]]
            log(stage,"position" if stage=="V6A" else "source_only",r["hold"],r.get("method","bn"),r["seed"],
                r["updates"],file+f":{j}|"+scores+f":{i}",r["checkpoint"],cm,sub)
    return rows


def queue(rows):
    jobs = []
    for m in plan["allowed"]:
        name = "person" if m in ("scan","iid") else m
        manifest = Path(f"artifacts/paper_full_v2/{name}.json")
        assert sha(manifest)==sha(Path(f".tools/paper_full/{name}/index.json"))
        sizes = [v["shape"][0] for v in json.loads(manifest.read_bytes())["records"] if v["file"].endswith("_0.npz")]
        for j,r in enumerate(t for t in rows if t["stage"]=="V1" and t["mode"]==m):
            h = r["hold"]
            n = min(x for i,x in enumerate(sizes) if i!=h)
            if m=="iid":
                n = round(.8*json.loads(r["recipe"])["segments"])*38
            reuse = m=="person" and r["method"]=="SDMix"
            jobs.append(dict(id=f"{m}-{j:03d}",mode=m,hold=h,method=r["method"],seed=r["seed"],
                       params=r["recipe"],updates=n*plan["epochs"]//plan["batch"]+1,
                       check=plan["person_and_scan_check" if m in ("person","scan") else "other_check"],
                       action="reuse" if reuse else "fit",manifest=sha(manifest)))
    return jobs


def coverage(rows):
    result = []
    for r in csv.DictReader((paper/"comparison.csv").open(encoding="utf8")):
        if r["target"]=="-":
            continue
        mode = modes.get(r["data"],"sealed")
        for seed in plan["seeds"]:
            matches = [i for i,t in enumerate(rows,2) if t["mode"]==mode and str(t["hold"])==r["target"]
                       and t["method"]==r["method"] and t["seed"]==seed and t["acc"]!=""]
            full = [i for i in matches if rows[i-2]["updates"]>100]
            if mode=="sealed":
                status,gap = "HOLD","same USC cohort, unknown split/channel map"
            elif r["method"]=="GILE":
                status,gap = "PORT_REQUIRED","target selection disallowed, need source-validation VAE"
            else:
                status = "FULL_APPROX" if full else "SHORT_ONLY"
                gap = {"person":"NPY and order","position":"site IDs and synchronization",
                       "shar":"trial split and pockets","pam":"user groups and missing samples"}[mode]
                assert matches
            result.append(dict(table=r["table"],data=r["data"],source=r["source"],target=r["target"],
                        method=r["method"],seed=seed,paper_pct=r["paper_acc_pct"],paper_se=r["paper_se_pp"],
                        status=status,history_csv_lines="|".join(map(str,matches)),gap=gap,
                        inputs="artifacts/paper_full_v2/"+mode+".json" if mode!="sealed" else "HOLD",
                        entry="src/paper_v1.py:fit" if matches else ("GILE/main_shar.py adaptation needed" if mode!="sealed" else "NONE"),
                        config="configs/paper_v1.json" if matches else "NR",
                        full_acc="|".join(str(rows[i-2]["acc"]) for i in full)))
    assert len(result)==648
    return result


def figures(jobs):
    rows = []
    readings = list(csv.DictReader((paper/"figure_readings.csv").open(encoding="utf8")))
    for panel,method in [("6a","Mixup"),("6b","SDMix"),("6c","DeepAll"),("7a","Mixup"),("7b","SDMix")]:
        readings.append(dict(panel=panel,series=method,setting="visual",approximate_pct=""))
    for r in readings:
        p,s,x = r["panel"],r["series"],r["setting"]
        for seed in ([7] if p in ("6c","7a","7b") else plan["seeds"]):
            mode,h,m = "person",0,s
            param = {}
            if p.startswith("5"):
                mode,m = ("person" if p=="5a" else "sealed"),x
            elif p.startswith("7"):
                h = 3
            elif p.startswith("8"):
                mode,h,m = dict(zip("abcdef",["shar","person","pam","sealed","sealed","position"]))[p[1]],None,x
            elif p=="10":
                mode,h,param = "iid",-1,{"segments":{"10":5,"25":12,"50":24,"100":48}[x]}
            elif p=="9d":
                mode,h,m,param = ("person" if s=="max-L2" else "scan"),None if x=="avg" else int(x),"SDMix",{"radius":s}
            elif p.startswith("9") and s=="SDMix":
                k = {"9a":"alpha","9b":"top","9c":"gamma"}[p]
                param = {k:float(x)}
                if float(x)!=json.loads(Path(plan["models"]).read_bytes())[k]:
                    mode = "scan"
            keys = [j["id"] for j in jobs if j["mode"]==mode and j["method"]==m and j["seed"]==seed
                    and h in (None,j["hold"]) and param.items()<=json.loads(j["params"]).items()]
            assert keys or mode=="sealed",r
            rows.append(dict(**r,seed=seed,job_ids="|".join(keys),gap={
                "5":"averaging unknown","6":"class plot and embedding settings","7":"embedding settings",
                "8":"matched ablations","9":"other parameters and fold unknown","1":"whole-segment rounding"
                }[p[0]] if keys else "USC sealed"))
    return rows


if __name__ == "__main__":
    rows = history()
    jobs = queue(rows)
    cells = coverage(rows)
    figs = figures(jobs)
    print(Counter(t["stage"] for t in rows),Counter(t["status"] for t in cells),len(figs))
    for m in plan["allowed"]:
        a = [j["updates"] for j in jobs if j["mode"]==m and j["action"]=="fit"]
        print(m,len(a),sum(a))
    for name,table in [("history",rows),("before",cells),("jobs",jobs),("figures",figs)]:
        save(name+".csv",table)
