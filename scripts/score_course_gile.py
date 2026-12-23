"""Evaluate one GILE block, after verification of every source-only checkpoint."""
from pathlib import Path
import sys
import json

sys.path.insert(0,str(Path.cwd()))
from scripts.run_course_gile import c, cfg, setup, torch, confusion, model, reshape, work, fingerprint


def main(name):
    if name not in cfg["datasets"]:
        raise ValueError(name)
    prefix = "gile_"+name
    log = c.out/(prefix+"_training.jsonl")
    lock = json.loads((c.out/(prefix+"_lock.json")).read_bytes())
    if lock["origin"]["hashes"]!=fingerprint(name) or c.v1.sha(log)!=lock["sha256"]:
        raise ValueError("Lock invalid")
    rows = list(map(json.loads,log.read_bytes().splitlines()))
    keys = [(h,s) for s in cfg["seeds"] for h in range(4)]
    if [(r["hold"],r["seed"]) for r in rows]!=keys:
        raise ValueError("Incomplete GILE block")
    dest = c.out/(prefix+"_scores.jsonl")
    if dest.exists():
        raise FileExistsError(dest)
    files = [work/name/f"{h}-{s}"/"best.pt" for h,s in keys]
    for p,r in zip(files,rows):
        if c.v1.sha(p)!=r["checkpoint"] or r["chosen"]!=max(r["trace"],key=lambda a:a[4])[0]:
            raise ValueError("GILE best mismatch")
    setup()
    data = []
    net,args = model(name)
    for r,p in zip(rows,files):
        score = p.with_name("score.json")
        if not score.exists():
            ck = torch.load(p,weights_only=True)
            if ck["epoch"]!=r["chosen"]:
                raise ValueError("Invalid selected epoch")
            net.load_state_dict(ck["weights"])
            x,y = c.v.load(name,r["hold"],2)
            cm = confusion(net,reshape((x-ck["mu"])/ck["sigma"]),y,args.n_class).numpy()
            c.put(score,dict(id=f"{prefix}-{r['hold']}-{r['seed']}",sha256=r["checkpoint"],
                             cm=cm.tolist(),support=cm.sum(1).tolist(),**c.v1.metric(cm)))
        result = json.loads(score.read_bytes())
        if result["sha256"]!=r["checkpoint"]:
            raise ValueError("Wrong score")
        data.append(result)
    with dest.open("x",newline="\n") as f:
        for r in data:
            print(json.dumps(r,allow_nan=False),file=f)
    print(prefix,len(data),c.v1.sha(dest))


if __name__=="__main__":
    for arg in sys.argv[1:]:
        main(arg)
