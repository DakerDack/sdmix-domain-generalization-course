"""Optional A10 scheduler. Put alongside the original usc68_a10.py, outside SDMixUSC68."""
import contextlib
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "2"
entry = Path(__file__).with_name("usc68_a10.py")
if hashlib.sha256(entry.read_bytes()).hexdigest()!="50ef7c6e0d54a53d61f1db574d30dc24438bd8416adfd9be5b2d34ed7b48e3b2":
    raise SystemExit("Use the original usc68_a10.py")
import usc68_a10 as g
from usc68_a10 import torch


def init(sync):
    global barriers
    barriers = sync
    g.setup()


def probe(n,steps):
    torch.manual_seed(7)
    net,args = g.model()
    opts = [torch.optim.Adam(net.parameters(),lr=v) for v in g.cfg["lr"]]
    x = torch.randn(64,6,200,device="cuda").reshape(64,200,6)
    y = torch.arange(64,device="cuda")%12
    dom = torch.zeros_like(y)
    for _ in range(6):
        g.step(net,args,opts,x,y,dom)
    torch.cuda.synchronize()
    barriers[n].wait(timeout=90)
    start = time.monotonic()
    for _ in range(steps):
        g.step(net,args,opts,x,y,dom)
    torch.cuda.synchronize()
    end = time.monotonic()
    digest = hashlib.sha256()
    for v in net.state_dict().values():
        digest.update(v.detach().cpu().numpy().tobytes())
    return start,end,digest.hexdigest()


def benchmark(limit,steps=60):
    ctx = mp.get_context("spawn")
    sync = {n:ctx.Barrier(n) for n in range(1,limit+1)}
    rates = {}
    with ProcessPoolExecutor(limit,mp_context=ctx,initializer=init,initargs=(sync,)) as pool:
        for n in sync:
            if g.stop.exists():
                break
            batch = [pool.submit(probe,n,steps) for _ in range(n)]
            results = [f.result() for f in batch]
            if n==1:
                expected = results[0][2]
            if any(h!=expected for _,_,h in results):
                print("Probe weights differ. Keeping serial mode.",flush=True)
                return 1,rates
            span = max(b for a,b,h in results)-min(a for a,b,h in results)
            rates[n] = n*steps/span
            print(n,"workers:",round(rates[n],2),"combined batches/s;",
                  round(rates[n]/rates[1],2),"x serial",flush=True)
    if not rates:
        return 1,rates
    # Require 15% overall improvement and prefer fewer processes within 5% of peak.
    cutoff = max(rates[1]*1.15,max(rates.values())*.95)
    return next((n for n in rates if rates[n]>=cutoff),1),rates


def train_one(job,env):
    if g.stop.exists():
        return False
    try:
        print("RUN",job["id"],flush=True)
        # The original per-worker ETA assumes a single queue. Keep it in its own log.
        with (g.root/(job["id"]+".log")).open("a") as log,contextlib.redirect_stdout(log):
            return g.fit(job,env,job["updates"])
    except BaseException:
        g.stop.touch()
        (g.root/f"failed-{time.time_ns()}.txt").write_text(traceback.format_exc())
        raise


def dispatch(jobs,env,n):
    with ProcessPoolExecutor(n,mp_context=mp.get_context("spawn"),initializer=init,initargs=({},)) as pool:
        active = {}
        while jobs or active:
            while jobs and len(active)<n and not g.stop.exists():
                j = jobs.pop(0)
                active[pool.submit(train_one,j,env)] = j
            if not active:
                break
            finished = wait(active,timeout=60,return_when=FIRST_COMPLETED).done
            for f in finished:
                j = active.pop(f)
                print("DONE" if f.result() else "PAUSED",j["id"],flush=True)
            count = sum((g.folder(j)/"train.json").is_file() for j in g.gpu)
            print("GPU completed",count,"active",len(active),
                  "queued",len(jobs),flush=True)


def main():
    g.run("check")
    pending = [j for j in g.gpu if not g.verify(j)]
    if not pending:
        return g.export()
    meta = g.root/"environment.json"
    if not meta.is_file():
        raise SystemExit("Start the original A10 run first.")
    env = json.loads(meta.read_bytes())
    current = dict(torch=str(torch.__version__),python=g.platform.python_version(),numpy=g.np.__version__,
                   cuda=torch.version.cuda,device=torch.cuda.get_device_name(),signature=g.sig,
                   script=g.script_hash,policy="GILE from epoch 1, CPU partial runs excluded",
                   jobs=[j["id"] for j in g.gpu],cpu_env=g.sha(Path("results/environment.json")))
    if env!=current or shutil.disk_usage(".").free<3*2**30:
        raise SystemExit("Environment changed or disk low.")
    if g.stop.exists():
        g.stop.rename(g.root/f"paused-{time.time_ns()}")
    free = torch.cuda.mem_get_info()[0]//2**20
    cap = min(4,len(pending),(free-3072)//3584,len(os.sched_getaffinity(0))//2)
    if cap<2:
        return g.run("resume")
    n,rates = benchmark(cap)
    with (g.root/"starts.jsonl").open("a") as log:
        print(json.dumps(dict(time=time.time(),action="auto",pending=len(pending),workers=n,
                              scheduler=g.sha(Path(__file__)),synthetic_batches_per_s=rates)),file=log)
    print("SELECTED",n,"worker(s)",flush=True)
    if not g.stop.exists() and n==1:
        return g.run("resume")
    if not g.stop.exists():
        dispatch(pending,env,n)
    if g.stop.exists():
        print("PAUSED. Keep a10_results.",flush=True)
    else:
        g.export()


if __name__=="__main__":
    import fcntl
    if sys.argv[1:]!=["auto"]:
        raise SystemExit("Use python3 -u ../usc68_parallel.py auto")
    with Path(".usc68.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Training is still running. Wait for PAUSED.")
        main()
