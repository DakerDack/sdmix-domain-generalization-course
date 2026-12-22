"""Replay V5. Only source-side training and selection are available here."""
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations, product
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src import replay_fast as fast, replay_v3 as v
from src.performance_recovery.common import sha, write

cfg = Path("configs/replay_v5.json")
plan = Path("docs/paper_reproduction/replay_v5_plan.md")
c = json.loads(cfg.read_text())
work = Path(".tools/replay_v5")
public = Path("artifacts/replay_v5")
jobs = list(product(c["sites"],c["seeds"]))
raw = Path(".tools/course_sprint/dsads")


def indices(spec):
    users, start, end = spec
    return np.array([((u-1)*19+k)*60+t for u in users for k in range(19)
                     for t in range(start-1,end)],dtype=np.int64)


def check_split():
    assert set(c["sites"]).isdisjoint(c["reserved"])
    assert sorted(c["sites"]+c["reserved"])==list(range(5))
    for stage in ("development","final"):
        parts = list(c[stage].values())
        if stage=="development":
            parts.append(c["final"]["test"])
        for spec in parts:
            users,a,b = spec
            assert 1<=a<=b<=60 and len(set(users))==len(users) and set(users)<=set(range(1,9))
        for a,b in combinations(parts,2):
            assert set(a[0]).isdisjoint(b[0]) and (a[2]<b[1] or b[2]<a[1])
            assert not np.intersect1d(indices(a),indices(b)).size


def source(site, split, stage="development"):
    if site not in c["sites"] or split=="test":
        raise PermissionError("sealed position or test split")
    ids = indices(c[stage][split])
    if split=="train":
        ids = np.random.RandomState(v.c["seed_split"]).permutation(ids)
    x,y = [np.load(raw/f"dsads_{s}.npy",mmap_mode="r")[5*ids+site] for s in "xy"]
    assert np.array_equal(y,np.column_stack([ids//60%19,ids//1140,np.full(len(ids),site)]))
    assert x.shape==(len(ids),9,125) and np.isfinite(x).all()
    return torch.from_numpy(x.astype("f"))[:,:,None],torch.from_numpy(ids//60%19)


def fingerprints():
    return {str(p.as_posix()):sha(p) for p in (cfg,plan,Path("src/replay_v5.py"),v.cfg,
            Path("src/replay_fast.py"),Path("src/replay_v3.py"),Path("src/full_v2.py"))}


def freeze():
    check_split()
    v.old.check()
    assert c["recipe"]==v.cfg.as_posix() and c["seeds"]==v.c["seeds"]
    assert sha(v.cfg)=="2c488c310e2d3145f8d5cd039696d791374249c79e6436d59866803bebfe4ef2"
    # File digests only, no target records used for statistics.
    hashes = {k:sha(raw/(k+".npy")) for k in ("dsads_x","dsads_y")}
    assert all(h==v.old.v1.c[k] for k,h in hashes.items())
    public.mkdir(parents=True)
    write(public/"freeze.json",dict(files=fingerprints(),arrays=hashes,
          base=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
          python=platform.python_version(),numpy=np.__version__,torch=str(torch.__version__),
          os=platform.system(),threads=1,upstream=v.c["upstream"],
          cpu_snapshot=sha(v.old.work/"source.json")))


def setup():
    check_split()
    v.old.check()
    frozen = json.loads((public/"freeze.json").read_text())
    assert frozen["files"]==fingerprints() and frozen["cpu_snapshot"]==sha(v.old.work/"source.json")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def args_for(seed):
    from utils.util import get_args,set_random_seed
    from network.act_network import var_size
    with patch.object(sys,"argv",["train.py"]):
        args = get_args()
    args.dataset, args.algorithm, args.num_classes = "position","SDMix",19
    args.seed,args.seed1,args.N_WORKERS = v.c["seed_split"],seed,0
    args.mixupregtype = "ld-margin"
    args.mixupalpha,args.top_k,args.mixup_ld_margin = v.c["default"]
    assert (args.normstyle,args.disttype,args.layer,args.bottleneck)==("avg","2-norm","bn",256)
    assert (args.max_epoch,args.batch_size,args.checkpoint_freq)==(150,32,100)
    assert (args.lr,args.beta1,args.weight_decay,args.r_update_feq)==(.01,.5,.0005,1)
    var_size["position"] = dict(in_size=9,ker_size=9,fc_size=800)
    set_random_seed(seed)
    return args


def train(folder,hold,seed,smoke):
    from alg.algs.SDMix import SDMix
    from alg.opt import get_optimizer
    from datautil.mydataloader import InfiniteDataLoader
    args = args_for(seed)
    stage = "development" if hold in c["sites"] else "final"
    sites = [s for s in c["sites"] if s!=hold]
    trainsets = []
    for i,site in enumerate(sites):
        x,y = source(site,"train",stage)
        trainsets.append(TensorDataset(x,y,torch.full_like(y,i)))
    valid = [source(s,"select",stage) for s in sites]
    stream = zip(*(InfiniteDataLoader(d,None,args.batch_size,0) for d in trainsets))
    whole = [DataLoader(d,batch_size=64,shuffle=False) for d in trainsets]
    sizes = [len(d) for d in trainsets]
    period,total = v.old.schedule(sizes)
    assert total==(8016 if stage=="development" else 17813)
    if smoke:
        total = 2
    net = SDMix(args)
    opt = get_optimizer(net,args)
    logs, losses = [], []
    start = time.monotonic()
    best, guards = -1, 0
    for step in range(total):
        batch = next(stream)
        if step%period==0:
            fast.update_r(net,whole,19)
            for rr in net.class_r:
                guards += int((rr<v.c["guard"]).sum())
                rr.clamp_min_(v.c["guard"])
        loss = net.update(batch,opt,None)["class"]
        if not np.isfinite(loss):
            raise FloatingPointError(step)
        losses.append(loss)
        if step%100==0 or step==total-1:
            scores = [v.old.v1.metric(v.old.confusion(net,a,b,19))["acc"] for a,b in valid]
            score = float(np.mean(scores))
            logs.append([step,float(np.mean(losses)),score,scores])
            losses.clear()
            if score>best:
                best = score
                torch.save(dict(weights=net.state_dict(),step=step),folder/"best.pt")
            if step%1000==0 or step==total-1:
                write(folder/"trace.json",logs)
                print(hold,seed,step,total,round(time.monotonic()-start,2),flush=True)
    return dict(hold=hold,seed=seed,sites=sites,smoke=smoke,sizes=sizes,period=period,updates=total,
                best=best,step=max(logs,key=lambda x:x[2])[0],guards=guards,trace=logs,
                checkpoint=sha(folder/"best.pt"),freeze=sha(public/"freeze.json"),
                parameters=sum(p.numel() for p in net.parameters()),seconds=time.monotonic()-start)


def run(hold,seed,smoke=False):
    setup()
    if (hold,seed) not in jobs:
        raise PermissionError("development only")
    folder = work/("smoke" if smoke else "runs")/f"{hold}_{seed}"
    folder.mkdir(parents=True)
    try:
        write(folder/"result.json",train(folder,hold,seed,smoke))
    except Exception:
        (folder/"failure.txt").write_text(traceback.format_exc())
        raise


def launch(job):
    with (work/("%d_%d.log"%job)).open("x") as log:
        subprocess.run([sys.executable,"-B","-m","src.replay_v5",*map(str,job)],
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    print(job,"done",flush=True)


if __name__=="__main__":
    if sys.argv[1]=="freeze":
        freeze()
    elif sys.argv[1]=="all":
        assert json.loads((work/"smoke/1_7/result.json").read_text())["updates"]==2
        with ThreadPoolExecutor(5) as pool:
            list(pool.map(launch,jobs))
    else:
        run(int(sys.argv[1]),int(sys.argv[2]),"--smoke" in sys.argv)
