"""Evaluate a locked block once. Inputs for the sealed protocols have no entry here."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path.cwd()))
from src import course_fill as c


def locked(mode):
    jobs = c.jobs(mode)
    lock = json.loads((c.out/(mode+"_lock.json")).read_bytes())
    logs = c.out/(mode+"_training.jsonl")
    if c.signature()!=lock["origin"]["hashes"] or c.v1.sha(logs)!=lock["sha256"]:
        raise ValueError("Lock invalid")
    rows = list(map(json.loads,logs.read_bytes().splitlines()))
    if not jobs or len(rows)!=len(jobs):
        raise ValueError("Incomplete block")
    for j,r in zip(jobs,rows):
        c.check_inputs(j)
        c.verify(j,r)
    return rows


@torch.no_grad()
def score(r):
    j = r["job"]
    name = c.name_of(j)
    k = {"shar":17,"pam":12}.get(name,19)
    if j["action"]=="reuse":
        previous = json.loads(c.best(j).with_name("result.json").read_bytes())
        if previous["checkpoint"] != r["sha256"]:
            raise ValueError("Wrong V2 pair")
        cm = np.asarray(previous["result"]["confusion"])
    else:
        ck = torch.load(c.best(j),weights_only=True)
        if ck["step"] != r["chosen"]:
            raise ValueError("Step mismatch")
        if j["mode"]=="iid":
            pairs = [c.v.load("person",i,1) for i in range(4)]
        else:
            pairs = [c.v.load(name,j["hold"],2)]
        net = c.v1.network(pairs[0][0],k)
        net.load_state_dict(ck["weights"])
        net.eval()
        cm = np.zeros((k,k),dtype=np.int64)
        for x,y in pairs:
            preds = torch.cat([net((z-ck["mu"])/ck["sigma"]).argmax(1) for z in x.contiguous().split(256)])
            cm += torch.bincount(k*y+preds,minlength=k*k).reshape(k,k).numpy()
    if cm.shape!=(k,k) or cm.sum()==0:
        raise ValueError("Malformed matrix")
    return dict(id=j["id"],sha256=r["sha256"],cm=cm.tolist(),support=cm.sum(1).tolist(),
                precision=(np.diag(cm)/np.maximum(1,cm.sum(0))).tolist(),**c.v1.metric(cm))


def main(mode):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    c.v.check()
    block = locked(mode)
    dest = c.out/(mode+"_scores.jsonl")
    if dest.exists():
        raise FileExistsError(dest)
    results = []
    for r in block:
        file = c.work/r["job"]["id"]/"score.json"
        if not file.exists():
            c.put(file,score(r))
        t = json.loads(file.read_bytes())
        if t["sha256"] != r["sha256"] or t["id"]!=r["job"]["id"]:
            raise ValueError("Checkpoint mismatch")
        results.append(t)
    with dest.open("x",encoding="utf8",newline="\n") as f:
        for t in results:
            print(json.dumps(t,allow_nan=False),file=f)
    print(mode,len(results),c.v1.sha(dest))


if __name__=="__main__":
    main(sys.argv[1])
