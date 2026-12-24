"""Private offline queue. No target evaluation in this executable."""
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import sys
import time
import traceback
import zipfile
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED

sys.path.insert(0,str(Path.cwd()))
root = Path("results")
plan_path = Path("artifacts/usc68/plan.json")


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def resources():
    cpus = len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else os.cpu_count()
    mem = 0
    p = Path("/proc/meminfo")
    if p.exists():
        mem = int(next(l.split()[1] for l in p.read_text().splitlines() if l.startswith("MemAvailable:")))*1024
    for parent in [Path("/sys/fs/cgroup"),Path("/sys/fs/cgroup/cpu"),Path("/sys/fs/cgroup/memory")]:
        if (parent/"cpu.max").is_file():
            quota,period = (parent/"cpu.max").read_text().split()
            if quota!="max":
                cpus = min(cpus,int(quota)//int(period))
        elif (parent/"cpu.cfs_quota_us").is_file():
            quota = int((parent/"cpu.cfs_quota_us").read_text())
            if quota>0:
                cpus = min(cpus,quota//int((parent/"cpu.cfs_period_us").read_text()))
        for f,g in [("memory.max","memory.current"),("memory.limit_in_bytes","memory.usage_in_bytes")]:
            if (parent/f).is_file() and (parent/f).read_text().strip()!="max":
                mem = min(mem,int((parent/f).read_text())-int((parent/g).read_text()))
    return cpus,mem//2**20


def allocation(cpus,mem,heavy,light):
    # Reserve 4 GiB for OS/cache, 3.5 GiB per GILE and 1.5 GiB per CNN.
    cores = max(1,cpus-2)
    free = max(0,mem-4096)
    ng = min(heavy,cores//2,free//3584)
    nc = min(light,cores-2*ng,(free-3584*ng)//1536)
    return ng,nc


def verify(j,sig):
    d = root/j["id"]
    f = d/"train.json"
    if not f.exists():
        return False
    r = json.loads(f.read_bytes())
    t = r["trace"]
    u = j["updates"]
    step = u//100 if j["method"]=="GILE" else 100
    if (r["job"]!=j or r["signature"]!=sig or r["sha256"]!=sha(d/"best.pt") or
        [a[0] for a in t]!=list(range(step,u,step))+[u] or
        any(len(a[3])!=3 or not all(math.isfinite(v) for v in a[2]) or
            any(not 0<=v<=1 for v in a[3]) or abs(sum(a[3])/3-a[1])>1e-12 for a in t) or
        max(t,key=lambda a:a[1])[0]!=r["chosen"]):
        raise ValueError("Failed verification "+j["id"])
    return True


def fit(job,sig):
    if Path("STOP").exists():
        return
    d = root/job["id"]
    d.mkdir(exist_ok=True)
    try:
        from src.usc68 import train
        r = train(job,d,sig)
        if r is None:
            print("PAUSED",job["id"],flush=True)
            return
        tmp = d/"train.part"
        tmp.write_text(json.dumps(r,allow_nan=False))
        tmp.replace(d/"train.json")
        if not verify(job,sig):
            raise RuntimeError(job["id"])
        print("DONE",job["id"],job["updates"],round(r["seconds"],1),flush=True)
    except Exception:
        (d/f"failed-{time.time_ns()}.txt").write_text(traceback.format_exc())
        Path("STOP").touch()
        raise


def export(jobs,sig):
    count = sum(verify(j,sig) for j in jobs)
    name = Path(f"return_usc68_{count}_{time.time_ns()}.zip")
    with zipfile.ZipFile(name.with_suffix(".part"),"x",zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for f in [Path("SHA256SUMS"),plan_path,Path("configs/usc68.json"),*sorted(root.rglob("*"))]:
            if f.is_file() and f.suffix in ("",".txt",".pt",".json",".jsonl") and f.name!="resume.pt":
                z.write(f)
    name.with_suffix(".part").rename(name)
    print("Verified",count,"/ 204",name,sha(name),flush=True)


def main():
    action = sys.argv[1]
    plan = json.loads(plan_path.read_bytes())
    cfg = json.loads(Path("configs/usc68.json").read_bytes())
    sig = sha(Path("SHA256SUMS"))
    jobs = plan["jobs"]
    if sha(Path("configs/usc68.json"))!=plan["config"] or len(jobs)!=204 or len({j["id"] for j in jobs})!=204:
        raise ValueError("Queue mismatch")
    for j in jobs:
        if (j["table"] not in (4,5) or j["hold"] not in range(4) or j["seed"] not in cfg["seeds"] or
            j["method"] not in cfg["methods"]+(["GILE"] if j["table"]==4 else []) or
            j["sources"]!=[f"t{j['table']}-{i}" for i in range(4) if i!=j["hold"]]):
            raise ValueError(j)
    for key,r in plan["files"].items():
        if sha(Path(".tools/usc68/cache")/key)!=r["sha256"]:
            raise ValueError(key)
    pending = [j for j in jobs if not verify(j,sig)]
    heavy = [j for j in pending if j["method"]=="GILE"]
    light = [j for j in pending if j["method"]!="GILE"]
    light.sort(key=lambda j:(j["table"],j["method"] not in ("ANDMask","SDMix","CORAL"),-j["updates"]))
    cpus,mem = resources()
    ng,nc = allocation(cpus,mem,len(heavy),len(light))
    print("CPU",cpus,"free MiB",mem,"GILE workers",ng,"CNN workers",nc,flush=True)
    print("verified",204-len(pending),"of 204; remaining batches",sum(j["updates"] for j in pending),flush=True)
    if action=="export":
        export(jobs,sig)
        return
    import torch,numpy,scipy
    from src import usc68
    env = dict(torch=str(torch.__version__),python=platform.python_version(),numpy=numpy.__version__,
               scipy=scipy.__version__,arch=platform.machine(),cpu=torch.backends.cpu.get_cpu_capability(),
               signature=sig,base=cfg["base"])
    print(env,flush=True)
    if (env["torch"],env["numpy"],env["scipy"],env["python"])!=("2.8.0+cpu","2.3.4","1.16.3","3.13.3"):
        raise ValueError("Use bundled runtime")
    if action=="check":
        print("CHECK OK. No training or scoring.")
        return
    if action not in ("train","resume") or Path("STOP").exists():
        raise ValueError("Use bash run.sh resume after stop")
    if (heavy and not ng) or (light and not nc and not ng) or shutil.disk_usage(".").free<5*2**30:
        raise RuntimeError("Insufficient CPU, memory or disk")
    root.mkdir(exist_ok=True)
    origin = root/"environment.json"
    if origin.exists() and json.loads(origin.read_bytes())!=env:
        raise ValueError("Environment changed")
    if not origin.exists():
        origin.write_text(json.dumps(env))
    with (root/"starts.jsonl").open("a") as f:
        print(json.dumps(dict(time=time.time(),gile=ng,cnn=nc,cpu=cpus,mem=mem)),file=f)
    # Match a constant thread budget even as heavy jobs finish.
    if pending:
        import multiprocessing as mp
        cap = min(cpus-2,(mem-4096)//1536,len(pending))
        with ProcessPoolExecutor(max_workers=max(1,cap),mp_context=mp.get_context("spawn")) as pool:
            running = {}
            while True:
                if not Path("STOP").exists():
                    nh = sum(running.values())
                    nl = len(running)-nh
                    a,b = allocation(cpus,mem,len(heavy)+nh,len(light)+nl)
                    for tasks,n,flag in [(heavy,a-nh,1),(light,b-nl,0)]:
                        for _ in range(n):
                            running[pool.submit(fit,tasks.pop(0),sig)] = flag
                if not running:
                    break
                done = wait(running,timeout=60,return_when=FIRST_COMPLETED).done
                if not done:
                    print("active",len(running),"queued",len(heavy)+len(light),
                          "completed",len(list(root.glob("*/train.json"))),flush=True)
                for f in done:
                    running.pop(f)
                    f.result()
    export(jobs,sig)


if __name__=="__main__":
    main()
