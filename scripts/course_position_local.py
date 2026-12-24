"""Local shard only. The full-block lock and scoring wait for all cloud returns."""
import json
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from src import course_fill as c


def partition():
    path = c.out / "position_allocation.json"
    if c.v1.sha(path) != "bbde86f6009d8b7bafa2e0175b413bc483dac397852d7d0a4293736a300e1ca5":
        raise ValueError("Allocation changed")
    allocation = json.loads(path.read_bytes())
    jobs = c.jobs("position")
    if allocation["queue_sha256"] != c.v1.sha(c.queue):
        raise ValueError("Frozen queue changed")
    for name, holds, count in [("local", [0], 27), ("cloud", [1,2,3,4], 108)]:
        expected = [j["id"] for j in jobs if j["hold"] in holds]
        if expected != allocation[name] or len(set(expected)) != count:
            raise ValueError("Invalid partition")
    if set(allocation["local"]) & set(allocation["cloud"]):
        raise ValueError("Duplicate assignment")
    return [j for j in jobs if j["id"] in allocation["local"]]


def main():
    block = partition()
    if (c.out/"position_lock.json").exists() or not (c.out/"pam_scores.jsonl").exists():
        raise ValueError("Unexpected block state")
    c.v.check()
    meta = dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                hashes=c.signature(),python=platform.python_version(),torch=c.torch.__version__,
                numpy=c.np.__version__,workers=4,start=time.time(),local_only=[j["id"] for j in block],
                driver=c.v1.sha(Path(__file__)))
    stamp = c.work/"position-local-origin.json"
    if stamp.exists():
        old = json.loads(stamp.read_bytes())
        if any(old[k]!=meta[k] for k in ("driver","hashes","local_only")):
            raise ValueError("Changed local shard")
    else:
        c.put(stamp,meta)
    print("LOCAL ONLY",meta["local_only"],flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(c.train,block))
    for j in block:
        c.verify(j,json.loads((c.work/j["id"]/"train.json").read_bytes()))
    print("LOCAL VERIFIED 27/27. Hold for cloud import. No scoring.",flush=True)


if __name__=="__main__":
    main()
