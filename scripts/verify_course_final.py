"""Reconstruct the final paper tables from locked logs. No model or data access by default."""
import argparse
import csv
import io
import json
import statistics as stats
import zipfile
from collections import defaultdict
from pathlib import Path

from check_course_fill import audit, read, sha, metrics, plan
from semantic8_verify import supplement

base = Path("artifacts/usc68")
out = Path("artifacts/course_final")
sets = json.loads(Path("configs/usc68.json").read_bytes())["datasets"]


def check_matrix(s, files):
    j = s["job"]
    cm = s["confusion"]
    n = 12 if j["table"] == 4 else 6
    parts = [files[f"t{j['table']}-{j['hold']}-{k}.npz"] for k in range(2)]
    assert len(cm) == n and all(len(r) == n and min(r) >= 0 for r in cm)
    assert [sum(r) for r in cm] == [sum(col) for col in zip(*(p["support"] for p in parts))]
    assert set(s["per_user"]) == {str(i) for p in parts for i in p["users"]}
    for i in range(n):
        assert cm[i] == [sum(col) for col in zip(*(a[i] for a in s["per_user"].values()))]
        assert abs(s["recall"][i] - cm[i][i] / max(sum(cm[i]), 1)) < 1e-10
    for key, value in zip(("acc", "f1", "ba"), metrics(cm)):
        assert abs(s[key] - value) < 1e-10
    return stats.mean(cm[i][i] / max(sum(c), 1) for i, c in enumerate(zip(*cm)))


def collect(archive):
    jobs = json.loads((base / "plan.json").read_bytes())
    lock = json.loads((base / "locked.json").read_bytes())
    assert lock["scorer"] == sha(Path("scripts/score_usc68.py"))
    logs = (base / "training.jsonl").read_bytes().splitlines()
    assert len(logs) == len(jobs["jobs"]) == len(list((base / "scores").glob("*.json"))) == 204
    rows = []
    for i, (line, j) in enumerate(zip(logs, jobs["jobs"]), 1):
        ident = j["id"]
        path = base / "scores" / (ident + ".json")
        t, s = json.loads(line), json.loads(path.read_bytes())
        assert j == t["job"] == s["job"] and t["signature"] == lock["manifest"]
        step = j["updates"] // 100 if j["method"] == "GILE" else 100
        assert [a[0] for a in t["trace"]] == list(range(step, j["updates"], step)) + [j["updates"]]
        assert all(abs(stats.mean(a[3])-a[1]) < 1e-10 for a in t["trace"])
        assert t["chosen"] == s["chosen"] == max(t["trace"], key=lambda a: a[1])[0]
        precision = check_matrix(s, jobs["files"])
        rows.append(dict(id=ident, mode="t"+str(j["table"]), hold=j["hold"], method=j["method"],
                         seed=j["seed"], action="fit", updates=j["updates"], selected=t["chosen"],
                         seconds=t["seconds"], parameters=t["parameters"], n=sum(map(sum,s["confusion"])),
                         acc=s["acc"], f1=s["f1"], ba=s["ba"], precision=precision,
                         zero=s["recall"].count(0), absent=sum(not sum(r) for r in s["confusion"]),
                         log=f"artifacts/usc68/training.jsonl:{i}", score=path.as_posix(), sha256=t["sha256"]))
    if archive:
        import hashlib
        assert sha(archive) == lock["archive"]
        with zipfile.ZipFile(archive) as z:
            assert not z.testzip() and len(z.namelist()) == len(set(z.namelist()))
            for r, line in zip(rows, logs):
                prefix = "results/"+r["id"]+"/"
                assert z.read(prefix+"train.json").strip() == line
                assert hashlib.sha256(z.read(prefix+"best.pt")).hexdigest() == r["sha256"]
    old = [r for mode in plan["allowed"]+["gile_shar","gile_person","gile_pam"] for r in audit(mode)]
    assert len(old) == 582
    for r in old:
        local = r.pop("local")
        if archive:
            assert sha(local) == r["sha256"]
        for key in ("log","score"):
            r[key] = "artifacts/course_fill/"+r[key]
    return old+rows


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["data"],r["method"]].append(r)
    for (data, method), group in groups.items():
        result = dict(data=data,method=method,directions=len(group)//3,
                      paper_direction_mean=stats.mean(float(r["paper_pct"]) for r in group))
        for metric in ("acc","f1","ba"):
            points = [stats.mean(100*r[metric] for r in group if r["seed"] == seed) for seed in (7,17,27)]
            result[metric] = stats.mean(points)
            result[metric+"_sd"] = stats.stdev(points)
        yield result


def tables(rows, private=False):
    idx = {r["id"]:r for r in rows}
    assert len(idx) == 786
    matrix = []
    for a in read("after.csv"):
        table, data, target, method, seed = (a[k] for k in ("table","data","target","method","seed"))
        hold = sets.index(target) if table == "5" else int(target)
        if a["after"] == "HOLD":
            ident = f"t{table}-{hold}-{method}-{seed}"
            inputs, entry, config = "artifacts/usc68/plan.json","src/usc68.py:train","configs/usc68.json"
            gap = "USC groups ambiguous" if table == "4" else "reconstructed channel, resampling and user map"
        else:
            ident, inputs, gap = a["id"], a["inputs"], a["gap"]
            entry, config = "src/paper_v1.py:fit","configs/course_fill.json"
            if method == "GILE":
                entry, config, gap = "scripts/run_course_gile.py","configs/course_gile.json","adapted VAE, source selection"
        r = idx[ident]
        assert (r["hold"], r["method"], r["seed"]) == (hold, method, int(seed))
        assert all(Path(p).is_file() for p in (inputs,entry.split(":")[0],config))
        matrix.append(dict(table=table,data=data,source=a["source"],target=target,paper_pct=a["paper_pct"],
                           paper_se=a["paper_se"],status="FULL_APPROX",inputs=inputs,entry=entry,config=config,
                           gap=gap,delta_pp=r["acc"]*100-float(a["paper_pct"]),**r))
    assert len({r["id"] for r in matrix}) == len(matrix) == 648
    keys = defaultdict(set)
    for r in matrix:
        keys[r["data"],r["target"],r["method"]].add(r["seed"])
    assert len(keys)==216 and all(v=={7,17,27} for v in keys.values())
    figures = read("figure_results.csv")
    for r in figures:
        panel, method = r["panel"],r["setting"]
        if panel not in ("5b","8d","8e"):
            continue
        if method == "Semantic":
            r["gap"] = "NOT_RUN: no standalone Semantic in frozen USC68"
            continue
        ids = [f"t{4 if panel=='8d' else 5}-{h}-{method}-{r['seed']}"
               for h in ([1] if panel=="5b" else range(4))]
        r.update(job_ids="|".join(ids),scores="|".join(idx[k]["score"] for k in ids),
                 gap="reconstructed, macro averaging" if panel=="5b" else "reconstructed",
                 percent=stats.mean(100*idx[k][r["metric"]] for k in ids))
    pairs, panels = supplement(figures, sha, check_matrix, private)
    return {"runs":rows,"matrix":matrix,"summary":list(summarize(matrix)),"figures":figures,
            "semantic_pairs":pairs,"semantic_panels":panels}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--archive",type=Path,help="also verify private local checkpoints and return ZIP")
    p.add_argument("--write",action="store_true")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Do not disable audit assertions")
    rows = collect(args.archive)
    for name, data in tables(rows, bool(args.archive)).items():
        target = out/(name+".csv")
        buf = io.StringIO()
        w = csv.DictWriter(buf,data[0].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(data)
        content = buf.getvalue().encode()
        if args.write:
            if name == "figures" and target.read_bytes() == Path("artifacts/semantic8/before.csv").read_bytes():
                tmp = target.with_suffix(".tmp")
                tmp.write_bytes(content)
                tmp.replace(target)
            elif not target.exists():
                with target.open("xb") as f:
                    f.write(content)
        assert target.read_bytes().replace(b"\r\n",b"\n")==content, name
    print("216 cells x 3 seeds verified;",len(rows),"prior records + 24 Semantic fits; 378 figure records checked")


if __name__=="__main__":
    main()
