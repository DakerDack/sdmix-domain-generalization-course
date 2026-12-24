"""Local-only mechanism tests. Temporary fits cannot be exported as real jobs."""
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path.cwd()))
import torch
from src import usc68 as u

jobs = json.loads(Path("artifacts/usc68/plan.json").read_bytes())["jobs"]
assert len(jobs)==len({j["id"] for j in jobs})==204
assert all(f"t{j['table']}-{j['hold']}" not in j["sources"] for j in jobs)
original = u.load
called = []


def sample(key,k):
    called.append(key)
    x,y = original(key,k)
    idx = torch.linspace(0,len(y)-1,64).long()
    return x[idx],y[idx]


def test():
    u.plan.update(epochs=1,check=1)
    u.cfg.update(epochs=2)
    folder = Path(".tools/usc68")/f"smoke-{time.time_ns()}"
    folder.mkdir(parents=True)
    with patch.object(u,"load",sample):
        for j in jobs:
            if j["seed"]!=7 or j["hold"]!=0:
                continue
            called.clear()
            job = dict(j,updates=6 if j["method"]=="GILE" else 3)
            path = Path(folder)/j["id"]
            path.mkdir()
            t = time.time()
            full = u.train(job,path,"test")
            if j["method"] in ("GILE","SDMix","GroupDRO","DANN"):
                path = path/"restart"
                path.mkdir()
                assert u.train(job,path,"test",-2 if j["method"]=="GILE" else 1) is None
                resumed = u.train(job,path,"test")
                assert full["trace"]==resumed["trace"] and full["sha256"]==resumed["sha256"]
            assert set(called)==set(j["sources"])
            ck = torch.load(path/"best.pt",weights_only=True)
            assert ck["chosen"]==max(full["trace"],key=lambda row:row[1])[0]
            print(job["id"],"PASS",round(time.time()-t,2),full["parameters"],flush=True)
    try:
        u.inputs(dict(jobs[0],sources=["t4-0"]))
        raise AssertionError("Target guard")
    except ValueError:
        print("Wrong domain refused")


if __name__=="__main__":
    test()
